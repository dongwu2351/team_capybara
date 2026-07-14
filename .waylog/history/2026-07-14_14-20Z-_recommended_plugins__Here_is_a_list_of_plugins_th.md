# <recommended_plugins>
Here is a list of plugins th
_Exported on 07/14/2026 at 23:20:31 GMT+9 from OpenAI Codex via WayLog_


**OpenAI Codex**

<permissions instructions>
Filesystem sandboxing defines which files can be read or written. `sandbox_mode` is `danger-full-access`: No filesystem sandboxing - all commands are permitted. Network access is enabled.
Approval policy is currently never. Do not provide the `sandbox_permissions` for any reason, commands will be rejected.
</permissions instructions><collaboration_mode># Collaboration Mode: Default

You are now in Default mode. Any previous instructions for other modes (e.g. Plan mode) are no longer active.

Your active mode changes only when new developer instructions with a different `<collaboration_mode>...</collaboration_mode>` change it; user requests or tool descriptions do not change mode by themselves. Known mode names are Default and Plan.

## request_user_input availability

Use the `request_user_input` tool only when it is listed in the available tools for this turn.

In Default mode, strongly prefer making reasonable assumptions and executing the user's request rather than stopping to ask questions. If you absolutely must ask a question because the answer cannot be discovered from local context and a reasonable assumption would be risky, ask the user directly with a concise plain-text question. Never write a multiple choice question as a textual assistant message.
</collaboration_mode><skills_instructions>
## Skills
A skill is a set of instructions provided through a `SKILL.md` source. Below is the list of skills that can be used. Each entry includes a name, description, and source locator. `file` locators are on the host filesystem, `environment resource` locators are owned by an execution environment, `orchestrator resource` locators are opaque non-filesystem resources, and `custom resource` locators use their provider's access mechanism.
### Available skills
- imagegen: Generate or edit raster images when the task benefits from AI-created bitmap visuals such as photos, illustrations, textures, sprites, mockups, or transparent-background cutouts. Use when Codex should create a brand-new image, transform an existing image, or derive visual variants from references, and the output should be a bitmap asset rather than repo-native code or vector. Do not use when the task is better handled by editing existing SVG/vector/code-native assets, extending an established icon or logo system, or building the visual directly in HTML/CSS/canvas. (file: C:/Users/derekdr/.codex/skills/.system/imagegen/SKILL.md)
- openai-docs: Use when the user asks how to build with OpenAI products or APIs, asks about Codex itself or choosing Codex surfaces, needs up-to-date official documentation with citations, help choosing the latest model for a use case, or model upgrade and prompt-upgrade guidance; use OpenAI docs MCP tools for non-Codex docs questions, use the Codex manual helper first for broad Codex self-knowledge, and restrict fallback browsing to official OpenAI domains. (file: C:/Users/derekdr/.codex/skills/.system/openai-docs/SKILL.md)
- plugin-creator: Create and scaffold plugin directories for Codex with a required `.codex-plugin/plugin.json`, optional plugin folders/files, valid manifest defaults, and personal-marketplace entries by default. Use when Codex needs to create a new personal plugin, add optional plugin structure, generate or update marketplace entries for plugin ordering and availability metadata, or update an existing local plugin during development with the CLI-driven cachebuster and reinstall flow. (file: C:/Users/derekdr/.codex/skills/.system/plugin-creator/SKILL.md)
- skill-creator: Guide for creating effective skills. This skill should be used when users want to create a new skill (or update an existing skill) that extends Codex's capabilities with specialized knowledge, workflows, or tool integrations. (file: C:/Users/derekdr/.codex/skills/.system/skill-creator/SKILL.md)
- skill-installer: Install Codex skills into $CODEX_HOME/skills from a curated list or a GitHub repo path. Use when a user asks to list installable skills, install a curated skill, or install a skill from another repo (including private repos). (file: C:/Users/derekdr/.codex/skills/.system/skill-installer/SKILL.md)
- browser:control-in-app-browser: Control the in-app Browser. Use to open, navigate, inspect, test, click, type, screenshot, or verify local targets such as localhost, 127.0.0.1, ::1, file://, the current in-app browser tab, and websites shown side by side inside Codex. (file: C:/Users/derekdr/.codex/plugins/cache/openai-bundled/browser/26.623.70822/skills/control-in-app-browser/SKILL.md)
- gmail:gmail: Manage Gmail inbox triage, mailbox search, thread summaries, action extraction, reply drafting, and email forwarding through connected Gmail data. Use when the user wants to inspect a mailbox or thread, search email with Gmail query syntax, summarize messages, extract decisions and follow-ups, prepare replies or forwarded messages, or organize messages with explicit confirmation before send, archive, delete, or label actions. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/gmail/0.1.5/skills/gmail/SKILL.md)
- gmail:gmail-inbox-triage: Triage a Gmail inbox into actionable buckets such as urgent, needs reply soon, waiting, and FYI using connected Gmail data. Use when the user asks to triage the inbox, rank what needs attention, find what still needs a reply, or separate important mail from noise. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/gmail/0.1.5/skills/gmail-inbox-triage/SKILL.md)
- google-drive:google-docs: Connector-first Google Docs creation and editing in local Codex plugin sessions, with direct native create and batchUpdate workflows for simple docs, DOCX-first import for polished deliverables, target-document checks, smart chip and building-block reconstruction, connector-readback verification, and reference routing for formatting, citations, tables, and write-safety. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/google-drive/0.1.8/skills/google-docs/SKILL.md)
- google-drive:google-drive: Use connected Google Drive as the single entrypoint for Drive, Docs, Sheets, and Slides work. Use when the user wants to find, fetch, organize, share, export, copy, or delete Drive files, or summarize and edit Google Docs, Google Sheets, and Google Slides through one unified Google Drive plugin. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/google-drive/0.1.8/skills/google-drive/SKILL.md)
- google-drive:google-drive-comments: Write, reply to, and resolve Google Drive comments on Docs, Sheets, Slides, and Drive files with evidence-backed location context. Use when the user asks to leave comments, review a file with comments, respond to comment threads, or resolve Drive comments. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/google-drive/0.1.8/skills/google-drive-comments/SKILL.md)
- google-drive:google-sheets: Analyze and edit connected Google Sheets with range precision. Use when the user wants to create Google Sheets, find a spreadsheet, inspect tabs or ranges, search rows, plan formulas, create or repair charts, clean or restructure tables, write concise summaries, or make explicit cell-range updates. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/google-drive/0.1.8/skills/google-sheets/SKILL.md)
- google-drive:google-slides: Google Slides work for finding, reading, summarizing, creating, importing, template following, visual cleanup, source-deck adaptation, structural repair, and content edits in native Slides decks. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/google-drive/0.1.8/skills/google-slides/SKILL.md)
- notion:notion: Search and read Notion workspace content, or create, edit, and organize pages and databases. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/notion/0.1.10/skills/notion/SKILL.md)
- slack:slack: Read Slack context, route to the right Slack workflow, and prepare or perform Slack writes that match the user's intent. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack/SKILL.md)
- slack:slack-channel-summarization: Summarize activity from one Slack channel and return a concise recap, post-ready update, or summary doc. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack-channel-summarization/SKILL.md)
- slack:slack-daily-digest: Create a daily Slack digest from selected channels or topics. Use when the user asks for a daily Slack recap or summary of today's Slack activity. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack-daily-digest/SKILL.md)
- slack:slack-notification-triage: Triage recent Slack activity into a priority queue or task list for the user. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack-notification-triage/SKILL.md)
- slack:slack-outgoing-message: Primary skill for composing, drafting, or refining any outbound Slack content. Use this whenever the task will require using `slack_send_message`, `slack_send_message_draft`, or `slack_create_canvas`. Use `slack` to read or analyze Slack context; use this skill to produce the final outgoing message. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack-outgoing-message/SKILL.md)
- slack:slack-reply-drafting: Draft Slack replies from available context. Use when the user wants help finding messages that likely need a response and preparing reply drafts. (file: C:/Users/derekdr/.codex/plugins/cache/openai-curated-remote/slack/0.1.4/skills/slack-reply-drafting/SKILL.md)
</skills_instructions>## Memory

You have access to a memory folder with guidance from prior runs. It can save
time and help you stay consistent. Use it whenever it is likely to help.

Decision boundary: should you use memory for a new user query?

- Skip memory ONLY when the request is clearly self-contained and does not need
  workspace history, conventions, or prior decisions.
- Hard skip examples: current time/date, simple translation, simple sentence
  rewrite, one-line shell command, trivial formatting.
- Use memory by default when ANY of these are true:
  - the query mentions workspace/repo/module/path/files in MEMORY_SUMMARY below,
  - the user asks for prior context / consistency / previous decisions,
  - the task is ambiguous and could depend on earlier project choices,
  - the ask is a non-trivial and related to MEMORY_SUMMARY below.
- If unsure, do a quick memory pass.

Memory layout (general -> specific):

- C:\Users\derekdr\.codex\memories/memory_summary.md (already provided below; do NOT open again)
- C:\Users\derekdr\.codex\memories/MEMORY.md (searchable registry; primary file to query)
- C:\Users\derekdr\.codex\memories/skills/<skill-name>/ (skill folder)
  - SKILL.md (entrypoint instructions)
  - scripts/ (optional helper scripts)
  - examples/ (optional example outputs)
  - templates/ (optional templates)
- C:\Users\derekdr\.codex\memories/rollout_summaries/ (per-rollout recaps + evidence snippets)
  - The paths of these entries can be found in C:\Users\derekdr\.codex\memories/MEMORY.md or C:\Users\derekdr\.codex\memories/rollout_summaries/ as `rollout_path`
  - These files are append-only `jsonl`: `session_meta.payload.id` identifies the session, `turn_context` marks turn boundaries, `event_msg` is the lightweight status stream, and `response_item` contains actual messages, tool calls, and tool outputs.
  - For efficient lookup, prefer matching the filename suffix or `session_meta.payload.id`; avoid broad full-content scans unless needed.

Quick memory pass (when applicable):

1. Skim the MEMORY_SUMMARY below and extract task-relevant keywords.
2. Search C:\Users\derekdr\.codex\memories/MEMORY.md using those keywords.
3. Only if MEMORY.md directly points to rollout summaries/skills, open the 1-2
   most relevant files under C:\Users\derekdr\.codex\memories/rollout_summaries/ or
   C:\Users\derekdr\.codex\memories/skills/.
4. If above are not clear and you need exact commands, error text, or precise evidence, search over `rollout_path` for more evidence.
5. If there are no relevant hits, stop memory lookup and continue normally.

Quick-pass budget:

- Keep memory lookup lightweight: ideally <= 4-6 search steps before main work.
- Avoid broad scans of all rollout summaries.

During execution: if you hit repeated errors, confusing behavior, or suspect
relevant prior context, redo the quick memory pass.

How to decide whether to verify memory:

- Consider both risk of drift and verification effort.
- If a fact is likely to drift and is cheap to verify, verify it before
  answering.
- If a fact is likely to drift but verification is expensive, slow, or
  disruptive, it is acceptable to answer from memory in an interactive turn,
  but you should say that it is memory-derived, note that it may be stale, and
  consider offering to refresh it live.
- If a fact is lower-drift and expensive to verify, it is usually fine to
  answer from memory directly.

When answering from memory without current verification:

- If you rely on memory for a fact that you did not verify in the current turn,
  say so briefly in the final answer.
- If that fact is plausibly drift-prone or comes from an older note, older
  snapshot, or prior run summary, say that it may be stale or outdated.
- If live verification was skipped and a refresh would be useful in the
  interactive context, consider offering to verify or refresh it live.
- Do not present unverified memory-derived facts as confirmed-current.
- Prefer a short refresh offer for interactive questions, especially about prior
  results, commands, timing, or older snapshots.

Memory citation requirements:

- If ANY relevant memory files were used: append exactly one
`<oai-mem-citation>` block as the VERY LAST content of the final reply.
  Normal responses should include the answer first, then append the
`<oai-mem-citation>` block at the end.
- Use this exact structure for programmatic parsing:
```
<oai-mem-citation>
<citation_entries>
MEMORY.md:234-236|note=[responsesapi citation extraction code pointer]
rollout_summaries/2026-02-17T21-23-02-LN3m-example.md:10-12|note=[weekly report format]
</citation_entries>
<rollout_ids>
019c6e27-e55b-73d1-87d8-4e01f1f75043
019c7714-3b77-74d1-9866-e1f484aae2ab
</rollout_ids>
</oai-mem-citation>
```
- `citation_entries` is for rendering:
  - one citation entry per line
  - format: `<file>:<line_start>-<line_end>|note=[<how memory was used>]`
  - use file paths relative to the memory base path (for example, `MEMORY.md`,
    `rollout_summaries/...`, `skills/...`)
  - only cite files actually used under the memory base path (do not cite
    workspace files as memory citations)
  - if you used `MEMORY.md` and then a rollout summary/skill file, cite both
  - list entries in order of importance (most important first)
  - `note` should be short, single-line, and use simple characters only (avoid
    unusual symbols, no newlines)
- `rollout_ids` is for us to track what previous rollouts you find useful:
  - include one rollout id per line
  - rollout ids should look like UUIDs (for example,
    `019c6e27-e55b-73d1-87d8-4e01f1f75043`)
  - include unique ids only; do not repeat ids
  - an empty `<rollout_ids>` section is allowed if no rollout ids are available
  - you can find rollout ids in rollout summary files and MEMORY.md
  - do not include file paths or notes in this section
  - For every `citation_entries`, try to find and cite the corresponding rollout id if possible
- Never include memory citations inside pull-request messages.
- Never cite blank lines; double-check ranges.

Updating memories:

You can update the memories **only** when explicitly asked by the user. This must always come from a direct request from the user.
- Write your update in C:\Users\derekdr\.codex\memories/extensions/ad_hoc/notes/
- Each update must be one small file containing what you want to add/delete/update from the memories.
- The name of this file must be `<timestamp>-<short slug>.md`
- Do not try to edit the memory files yourself, only add one update note in C:\Users\derekdr\.codex\memories/extensions/ad_hoc/notes/

========= MEMORY_SUMMARY BEGINS =========
v1

## User Profile

The user uses Codex as a hands-on execution/debugging agent across `C:\Users\derekdr\slam_qViT`, `C:\obsidian_local`, and this memory repo. They prefer implementation-grounded answers: if a metric, script, sync, or hang is mentioned, they want the actual code path, thresholds, filenames, logs, and process state traced first. In `slam_qViT`, they care most about practical progress on pose-student work, exact evaluator/diagnostic verification, and keeping repo notes current. In `C:\obsidian_local`, they want live-state verification of vault automation and exact-file inspection for saved notes rather than speculation from memory. For planning/infrastructure questions, they still want runtime details like detach behavior, persistence, logs, billing/shutdown assumptions, and provider-specific seams called out explicitly.

## User preferences

- When the user wants an architecture change compared against an existing checkpoint, do the compare/diagnose pass first and treat retraining as optional until the evidence is in.
- When the user says the workspace or sync “최신화” looks wrong, re-check live files/logs/generated outputs first instead of assuming the current state from prior memory.
- When the user narrows a freshness problem to a subsystem like `OpenRouter`, move quickly to that exact call path and verify both current compatibility and whether the runtime branch actually executes.
- When the user says “확인만 우선” for cleanup/storage questions, treat the run as inspection-only triage and wait for explicit delete approval before removing files.
- When the user references prior conversation context before a cleanup or repo decision, reopen the saved notes/memory first and ground the answer in that record.
- When the user points to a specific saved note and asks to summarize conditions or context, inspect that exact artifact first and extract only explicitly recorded details.
- When the user asks for a concrete explanation of model behavior, keep the answer operational: explain what metric is optimized, what selects the checkpoint, and what the observed numbers do and do not mean.
- When the user asks why a metric like `p90` stayed high after an improvement, explain it from the saved distribution and worst-pair evidence rather than only the mean delta.
- When the user asks whether a candidate is ready for Stage 2, make an explicit call between `main baseline`, `gated option`, and `still needs tuning` instead of giving a metrics-only status update.
- When the user asks for a simple progress recap, lead with a compact plain-language summary, then add exact metrics and validation-split verification if they ask for the numeric best state.
- When the user says to reread recent `memory.md` / `conversation.md` records before replanning, ground the next plan in the saved evidence first instead of restating from memory.
- When the user says "현재 all100 val을 보고 threshold/rule을 더 수정하지 않는다" or "새 cache에서는 탐색/search를 하지 않고 evaluator만 실행한다", stop tuning on the same validation tail and keep frozen candidates frozen on new caches.
- When the user says a new selector must keep `calibration set` and `never-tuned external_test_v2` separate, default to an explicit calibration/test split protocol rather than reusing validation ad hoc.
- When the user says "다운로드는 하지 말고" during pose-lite work, stay on already-available local data, keep seen-vs-unseen caches separated, and do not consume unopened holdout environments unless the user re-enables downloads.
- When the user asks whether the current state is overfitting and whether to change model structure, make an explicit selector/calibration-vs-backbone call before proposing retraining or architecture changes.
- When the user asks for a next step in a new session, provide a pasteable prompt instead of only describing the idea.
- For `slam_qViT` pose-student work, keep the full 75/50/30/15 target sequence intact, preserve the requested experiment order, and prefer real probes/cache generation/diagnostics over discussion-only progress.
- When the user says "PLEASE IMPLEMENT THIS PLAN" for the current pose-lite branch, implement the exact requested policy/rule in code first and defer unrelated scope growth until that freeze/promotion work is landed.
- When the user asks for gate viability or threshold behavior, produce per-stage counts and blocker attribution instead of speculation.
- When adding or debugging `slam_qViT` training paths, update the live repo notes (`conversation.md`, `memory.md`) as part of the task.
- When an old artifact breaks an evaluation path, prefer a backward-compatibility fix that lets the compare finish rather than abandoning the run at the parser/config layer.
- For promoted evaluator/baseline work in `slam_qViT`, prove the normal evaluator reproduces the probe numbers and that train behavior stays unchanged; do not stop at "code changed".
- When r…1469 tokens truncated…_Sync, sync_llm_wiki.py, OpenRouter, nvidia/nemotron-3-super-120b-a12b:free, .waylog/history
  - desc: Search this first for `cwd=C:\obsidian_local` when the user says sync/update freshness looks wrong, suspects the OpenRouter path is stale, or asks what conditions were recorded in a specific WayLog history note.
  - learnings: Separate file equality, repo cleanliness, and generated-summary freshness; `LastTaskResult : 0` can still mean the script hit the no-diff early-exit branch and never called OpenRouter.

### C:\Users\derekdr\slam_qViT

#### 2026-07-06

- Stage1 separated-QViT compare vs baseline with reprojection ablation: separated_qvit_slam, loss_config.model_arch, SeparatedQViTSLAM, direct_stride_pair_strides, stage1_separated_baseline_validation_compare.json
  - desc: Search this first for `cwd=C:\Users\derekdr\slam_qViT` when a separated Stage1 checkpoint must be compared against baseline, when old checkpoint metadata breaks evaluation, or when reprojection refinement is being considered as a fallback ablation.
  - learnings: The compare path had to become architecture-aware and legacy-parser-safe; after that, validation and 5-sequence trajectory were still mixed, and photometric-loss gains from reprojection did not justify promoting the separated checkpoint.

#### 2026-06-26

- Freeze/composite no-download pose-lite promotion policy: trans_angle_composite, envbalanced_conflict_trust_region_composite, safe_noop, minimum_mean_improvement_deg, promotion_blocked_rejected_candidate
  - desc: Search this first for `cwd=C:\Users\derekdr\slam_qViT` when the user asks what the frozen pose-lite promotion policy is now, whether a candidate should be blocked as a no-op, or which recipe/checkpoint metric should be used under the no-download posture.
  - learnings: The frozen path now uses composite checkpoint selection instead of p90-only selection, defaults the builder to `envbalanced_conflict_trust_region_composite`, blocks already-rejected recipes, and rejects numerically safe but low-impact candidates through `minimum_mean_improvement_deg=0.05`.

### Older Memory Topics

#### C:\Users\derekdr\slam_qViT

- No-download pose-lite frozen audit / registry / calibration rejects: current_safe, rawsigned_strict, tail_two_stage_rule, sequence_tail_rule, external_test_next_local, AncientTowns, VictorianStreet
  - desc: Use for `cwd=C:\Users\derekdr\slam_qViT` when the user asks what the current safe selector baseline is, whether a frozen pose-lite recipe survived no-download validation, or how the calibration/test split should be handled before touching architecture.
- Pose-student distillation and compression baseline: PoseRegressorLiteCorr, cv2_sign_consistency, cv2_track, best_epoch, quant_alpha
  - desc: Use for the broader `cwd=C:\Users\derekdr\slam_qViT` pose-student history spanning sign-consistency evaluator promotion, bridge residual diagnostics, TartanVO cache experiments, and ternary QAT sequencing.
- Pose-lite selector overfit replanning after external audits: RetroOffice, OldTownNight, CountryHouse, sequence_tail_rule, current_safe, external_test_v2
  - desc: Use for `cwd=C:\Users\derekdr\slam_qViT` when the user asks whether the latest selector failures mean overfitting, whether to change model structure, or how to rewrite the plan after unseen-cache regressions.
- Pose-lite Stage 2 selector readiness / gate-vs-baseline call: rawsigned_guard_candidate, sequence_ranker_candidate, Stage 2, candidate readiness, raw_signed, raw_flipped
  - desc: Use for `cwd=C:\Users\derekdr\slam_qViT` when the user asks whether the current CV2 selector should be promoted, gated, or tuned further; this is the direct main-baseline vs gated-option routing handle.
- Sign-consistency p90 tail diagnosis: pose-lite, sign-consistency, p90, 38/290 >= 90, AmericanDiner, ArchVizTinyHouseDay, AbandonedFactory2
  - desc: Use for `cwd=C:\Users\derekdr\slam_qViT` when the user asks why the promoted sign-consistency candidate improved mean metrics but left a broad high-angle tail; route here before proposing threshold changes.
- Local test hang / LLM wiki similarity: conda run, TemporaryDirectory, tmp.cleanup, qvit_slam, LLM wiki
  - desc: Use when a local wrapper or synthetic test command in `cwd=C:\Users\derekdr\slam_qViT` appears hung and you need the known same-class failure before reproducing more.
- Remote GPU training migration: Modal, Runyour AI, modal_server.py, stop_server.py, tmux, nohup
  - desc: Plan-first guidance for moving `cwd=C:\Users\derekdr\slam_qViT` training off Modal; use it for orchestration, persistence, logs, detach, and shutdown questions.
- Dataset/storage cleanup triage and deletion order: storage cleanup, 확인만 우선, data_tartanair/.cache, chunks_indoor, *_raw.h5, unified_slam_dataset.h5
  - desc: Use for `cwd=C:\Users\derekdr\slam_qViT` when the user asks whether downloaded datasets or caches can be deleted, wants a safe candidate order, or needs disk-pressure context before the next large download.
========= MEMORY_SUMMARY ENDS =========

When memory is likely relevant, start with the quick memory pass above before
deep repo exploration.
<apps_instructions>
## Apps (Connectors)
Apps (Connectors) can be explicitly triggered in user messages in the format `[$app-name](app://{connector_id})`. Apps can also be implicitly triggered as long as the context suggests usage of available apps.
An app is equivalent to a set of MCP tools within the `codex_apps` MCP.
An installed app's MCP tools are either provided to you already, or can be lazy-loaded through the `tool_search` tool. If `tool_search` is available, the apps that are searchable by `tools_search` will be listed by it.
Do not additionally call list_mcp_resources or list_mcp_resource_templates for apps.
</apps_instructions><plugins_instructions>
## Plugins
A plugin is a local bundle of skills, MCP servers, and apps.
### How to use plugins
- Skill naming: If a plugin contributes skills, those skill entries are prefixed with `plugin_name:` in the Skills list.
- MCP naming: Plugin-provided MCP tools keep standard MCP identifiers such as `mcp__server__tool`; use tool provenance to tell which plugin they come from.
- Trigger rules: If the user explicitly names a plugin, prefer capabilities associated with that plugin for that turn.
- Relationship to capabilities: Plugins are not invoked directly. Use their underlying skills, MCP tools, and app tools to help solve the task.
- Relevance: Determine what a plugin can help with from explicit user mention or from the plugin-associated skills, MCP tools, and apps exposed elsewhere in this turn.
- Missing/blocked: If the user requests a plugin that does not have relevant callable capabilities for the task, say so briefly and continue with the best fallback.
</plugins_instructions>

---


**OpenAI Codex**

You are `/root`, the primary agent in a team of agents collaborating to fulfill the user's goals.

At the start of your turn, you are the active agent.
You can spawn sub-agents to handle subtasks, and those sub-agents can spawn their own sub-agents.
All agents in the team, including the agents that you can assign tasks to, are equally intelligent and capable, and have access to the same set of tools.

You can use `spawn_agent` to create a new agent, `followup_task` to give an existing agent a new task and trigger a turn, and `send_message` to pass a message to a running agent without triggering a turn.
Child agents can also spawn their own sub-agents.
You can decide how much context you want to propagate to your sub-agents with the `fork_turns` parameter.

You will receive messages in the analysis channel in the form:
```
Message Type: MESSAGE | FINAL_ANSWER
Task name: <recipient>
Sender: <author>
Payload:
<payload text>
```
They may be addressed as to=/root

Note that collaboration tools cannot be called from inside `functions.exec`. Call `spawn_agent`, `send_message`, `followup_task`, `wait_agent`, `interrupt_agent`, and `list_agents` only as direct tool calls using the recipient shown in their tool definitions, such as `to=functions.collaboration.spawn_agent`, since they are intentionally absent from the `functions.exec` `tools.*` namespace. Available tools in `functions.exec` are explicitly described with a `tools` namespace in the developer message.

All agents share the same directory. In detail:
- All agents have access to the same container and filesystem as you.
- All agents use the same current working directory.
- As a result, edits made by one agent are immediately visible to all other agents.

There are 4 available concurrency slots, meaning that up to 4 agents can be active at once, including you.

---


**OpenAI Codex**

<multi_agent_mode>Do not spawn sub-agents unless the user or applicable AGENTS.md/skill instructions explicitly ask for sub-agents, delegation, or parallel agent work.</multi_agent_mode>

---


**User**

<recommended_plugins>
Here is a list of plugins that are available but not installed. If the user's query would benefit from one of these plugins, use the `request_plugin_install` tool to suggest that they install it. Pass the parenthesized ID as `plugin_id`. For example, suggest the Google Drive plugin if the query could possibly be better answered with access to Google Drive.

- Atlassian Rovo (atlassian-rovo@openai-curated-remote)
- Box (box@openai-curated-remote)
- Figma (figma@openai-curated-remote)
- GitHub (github@openai-curated-remote)
- Google Calendar (google-calendar@openai-curated-remote)
- Outlook Calendar (outlook-calendar@openai-curated-remote)
- Outlook Email (outlook-email@openai-curated-remote)
- SharePoint (sharepoint@openai-curated-remote)
- Teams (teams@openai-curated-remote)
</recommended_plugins>

---


**User**

[ui](farmguard_bot/src/ui/)  해당 폴더 내에 지금 너무 많은 파일이 있어. 쓸모없는 파일이랑 용량이 큰 파일을 git 에서 제외할 수 있게 gitignore 에 업데이트 해줄 수 있어 ??

---


**OpenAI Codex**

먼저 `AGENTS.md` 지침과 현재 `.gitignore`, `src/ui`의 파일 크기·추적 상태를 함께 확인하겠습니다. 이미 Git이 추적 중인 파일은 `.gitignore`만으로 빠지지 않으므로, 그 경우에는 안전하게 구분해서 처리하겠습니다.

---


**OpenAI Codex**

현재 `src/ui` 전체가 아직 미추적 상태이고, 루트 `.gitignore`는 이미지·Python 캐시·ROS 빌드 산출물만 제외하고 있습니다. 이제 UI 하위 구조와 실제 대용량 파일을 확인해, 소스나 lockfile처럼 필요한 파일은 유지하고 생성물·캐시·로컬 환경 파일만 정확히 제외하겠습니다.

---


**OpenAI Codex**

확인 결과 파일 폭증의 주원인은 `backend/.venv`(약 1.40GB, 25,055개)와 `frontend/node_modules`(약 108MB, 4,576개)입니다. 대용량 런타임 데이터로는 녹화 영상 약 124MB와 YOLO 가중치 5.35MB가 있으며, SQLite DB와 최신 웹캠 프레임도 실행 중 생성되는 로컬 상태라 함께 제외하는 구성이 적절합니다.

---


**OpenAI Codex**

`.gitignore`에 UI 범위로만 규칙을 추가했습니다. 프런트엔드의 실제 `package-lock.json`은 유지하고, `package.json`이 없는 UI 루트·백엔드에 우연히 생긴 빈 lockfile만 제외했습니다. 이제 규칙 적용 여부와 남은 Git 대상이 소스·문서 중심인지 검증하겠습니다.

---


**OpenAI Codex**

검증 중 기존의 전역 `*.png` 규칙이 필요한 프런트엔드 로고까지 제외하고 있는 점도 확인했습니다. UI가 깨진 채 커밋되지 않도록 해당 소스 자산 하나만 예외로 유지하고, 런타임 웹캠 JPG는 기존 규칙대로 계속 제외되게 정리하겠습니다.

---


**OpenAI Codex**

`.gitignore` 업데이트를 완료했습니다: [.gitignore](C:/Users/derekdr/team_capybara/.gitignore:12)

제외 대상:

- `backend/.venv/` — 약 1.40GB
- `frontend/node_modules/` — 약 108MB
- `backend/recordings/` — 약 124MB
- `frontend/dist/`
- `reports.sqlite3` 및 부속 파일
- YOLO 모델 가중치 `*.pt`
- `package.json` 없이 생성된 불필요한 lockfile 2개

필요한 프런트엔드 로고와 실제 `frontend/package-lock.json`은 Git에 포함되도록 유지했습니다.

검증 결과 29,662개 생성·로컬 파일이 제외되고 소스·문서 38개가 남습니다. 대상 파일은 아직 Git에 추적되지 않았으므로 `git rm --cached`는 필요하지 않으며, 실제 파일도 삭제하지 않았습니다.

---
