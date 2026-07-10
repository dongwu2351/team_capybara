import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from ultralytics import YOLO
import cv2

from amr.patrol_waypoints_config import (
    MODEL_PATH,
    START_TOPIC,
    TARGET_CLASS,
    WEBCAM_CONF_THRESHOLD,
    WEBCAM_INDEX,
)

class WebcamObserver(Node):
    def __init__(self):
        super().__init__('webcam_observer_node')
        
        # 주행 노드가 대기 중인 /undock_signal 토픽
        self.trigger_pub = self.create_publisher(Bool, START_TOPIC, 10)
        
        self.cap = cv2.VideoCapture(WEBCAM_INDEX)
        
        # 3. YOLO 모델
        self.model = YOLO(MODEL_PATH)
        
        # 신뢰도 임계값 설정 (예: 0.6 이상일 때만 인식)
        self.conf_threshold = WEBCAM_CONF_THRESHOLD
        
        # 중복 전송 방지용 플래그
        self.trigger_sent = False
        
        self.timer = self.create_timer(0.1, self.process_webcam)
        self.get_logger().info("관제탑 레이더 가동 완료...")

    def process_webcam(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().error("웹캠 영상을 불러올 수 없습니다.")
            return

        # YOLO
        results = self.model(frame, verbose=False)[0]
        
        car_detected = False
        for det in results.boxes:
            cls = int(det.cls[0])
            conf = float(det.conf[0])  # 신뢰도(confidence) 추출
            label = self.model.names[cls]
            
            # 타겟 class이고, 신뢰도가 임계값 이상일 때만 처리
            if label.lower() == TARGET_CLASS.lower() and conf >= self.conf_threshold:
                car_detected = True
                
                # 시각화 박스 그리기
                x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                # 화면에 텍스트와 신뢰도(%) 함께 표시
                text = f"TARGET DETECTED ({conf*100:.1f}%)"
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                break

        # 타겟 발견시 출동 명령 (True 발행)
        if car_detected and not self.trigger_sent:
            msg = Bool()
            msg.data = True
            self.trigger_pub.publish(msg)
            self.get_logger().info("확실한 타겟 발견! AMR에 출동 명령(True)을 전송했습니다.")
            self.trigger_sent = True  # 명령을 여러 번 보내지 않도록 잠금
            
        # 타겟이 사라지면 다시 탐색 모드로 돌아감
        elif not car_detected and self.trigger_sent:
            self.trigger_sent = False
            self.get_logger().info("타겟 소실 또는 신뢰도 미달. 재탐색 대기 중...")

        # 웹캠 화면 출력
        cv2.imshow("Webcam Observer", frame)
        cv2.waitKey(1)

def main():
    rclpy.init()
    node = WebcamObserver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
