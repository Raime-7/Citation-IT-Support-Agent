<div align="center">

<img src="assets/banner.svg" alt="Windows IT-Support Agent — an autonomous troubleshooting agent for Windows 11" width="100%">

Describe a problem in plain English. The agent plans a fix, asks you to approve it,
runs it in PowerShell or a real Chromium browser, checks the result, and keeps going
until the problem is solved — or it needs your help.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.3.3-7C5CFF?logo=langchain&logoColor=white&style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Playwright](https://img.shields.io/badge/Playwright-1.66-22D3EE?logo=playwright&logoColor=white&style=for-the-badge)](https://playwright.dev/python/)
[![Windows](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows11&logoColor=white&style=for-the-badge)]()
[![LLM](https://img.shields.io/badge/LLM-OpenRouter-F472B6?style=for-the-badge)](https://openrouter.ai/)

[Overview](#what-the-agent-is) · [Capabilities](#core-capabilities) · [Architecture](#how-the-agent-works-architecture) ·
[Install](#installation) · [Usage](#usage) · [Safety](#safety-model) · [Tests](#testing-and-evaluations)

</div>

It is built with [LangGraph](https://github.com/langchain-ai/langgraph) (a state-machine framework for agents), a tool-calling LLM (OpenRouter by default, but any provider works), and [Playwright](https://playwright.dev/python/) for browser automation.

> [!WARNING]
> **Safety first.** The agent can change system settings, install software, and (with your approval) run commands that delete or reboot. Read every approval screen before you press `a`.

---

## Table of contents

1. [What the agent is](#what-the-agent-is)
2. [Core capabilities](#core-capabilities)
3. [How the agent works (architecture)](#how-the-agent-works-architecture)
4. [What the agent can do (task catalogue)](#what-the-agent-can-do-task-catalogue)
5. [What the agent cannot do](#what-the-agent-cannot-do)
6. [Repository layout](#repository-layout)
7. [Installation](#installation)
8. [Configuration](#configuration)
9. [Usage](#usage)
10. [Using a different LLM provider](#using-a-different-llm-provider)
11. [Safety model](#safety-model)
12. [Audit log](#audit-log)
13. [Testing and evaluations](#testing-and-evaluations)
14. [Troubleshooting](#troubleshooting)
15. [Publishing to GitHub](#publishing-to-github)
16. [Limitations and roadmap](#limitations-and-roadmap)
17. [License](#license)

---

## What the agent is

Most "AI helpers" answer questions. This one **does the work**, the way a careful technician would:

1. **Diagnoses first.** It starts with read-only checks (adapter status, event logs, service state) so it does not change anything before it understands the problem.
2. **Makes one change at a time.** Every change is shown to you first.
3. **Verifies every change.** After a fix, it runs a second, read-only command that checks the real post-change state. A zero exit code is not treated as proof.
4. **Learns from results.** Each command's output is fed back to the planner, which decides the next step. Failed approaches are remembered and never repeated.
5. **Knows when to stop.** It has hard budgets for actions and failures. When it gets stuck, or needs information only you have (for example, "can you hear a test tone now?"), it asks instead of guessing.
6. **Reports honestly.** The final status is one of `SUCCESS`, `UNVERIFIED`, `NOT RESOLVED`, `CANCELLED`, `STOPPED`, or `DONE`. It never claims success without evidence.

### Final status badges

| Status | Badge | Meaning |
|---|---|---|
| `SUCCESS` | ![SUCCESS](https://img.shields.io/badge/SUCCESS-34D399?style=for-the-badge&labelColor=0F172A) | Fix verified, or the diagnostic answered the task |
| `UNVERIFIED` | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-FBBF24?style=for-the-badge&labelColor=0F172A) | A change ran, but no successful check confirmed it |
| `NOT RESOLVED` | ![NOT RESOLVED](https://img.shields.io/badge/NOT_RESOLVED-F87171?style=for-the-badge&labelColor=0F172A) | The agent could not fix the problem |
| `CANCELLED` | ![CANCELLED](https://img.shields.io/badge/CANCELLED-F472B6?style=for-the-badge&labelColor=0F172A) | You stopped the task |
| `STOPPED` | ![STOPPED](https://img.shields.io/badge/STOPPED-94A3B8?style=for-the-badge&labelColor=0F172A) | The agent paused and you chose to end it |
| `DONE` | ![DONE](https://img.shields.io/badge/DONE-22D3EE?style=for-the-badge&labelColor=0F172A) | Finished a read-only task or hit a repeat guard |

---

## Core capabilities

### 1. Plan, approve, execute, verify loop
Each iteration is a cycle: the LLM proposes one action, you approve it, the action runs, a verification command checks the result, and the outcome becomes context for the next proposal. This loop repeats until the agent reports `Done`, hits a limit, or you cancel.

### 2. Self-verification
- Every **change** (anything with `is_read_only=false`) must include a `verify_command`. The code rejects a proposal without one and asks the model to fix it.
- The verification output is appended to the agent's context (`VERIFICATION (after the change)`), so the planner sees the real state.
- If the model says `Done` while a change is still unverified, the graph **blocks** that claim and forces one read-only check first (`nudged` flag). It only gets one nudge per change, so it cannot loop on this rule.

### 3. Bounded loops (anti-runaway)
Two counters stop runaway behaviour:
| Limit | Default | Meaning |
|---|---|---|
| `MAX_FAILS` | 3 | Failed fixes before the agent pauses and asks you |
| `MAX_ACTIONS` | 12 | Total actions before the agent pauses and asks you |

When you choose to continue, the budget is extended by the same amount (`MAX_FAILS`/`MAX_ACTIONS` are added to the counters), so you stay in control. The recursion limit is also raised only as far as needed (`recursion_limit: 1000` in the CLI).

### 4. Anti-loop safeguards
- **Failed-command memory.** Every command that failed is stored (normalised, case-insensitive) in `failed`. If the model proposes it again, the proposal is blocked and counted as a failed fix. A stubborn model therefore reaches the limit and stops.
- **Duplicate-success detection.** If the same command just succeeded, its output is already in `LATEST RESULT`. The agent is told to call `Done` or change approach. On the second repeat it stops automatically with the output as its summary.
- **Latest-result priority.** The planner always sees the newest output in full, while older history is truncated, so it never re-runs a command "to refresh" data.

### 5. "Hill-climbing-style" iterative improvement
Strictly speaking this is not numerical hill climbing (there is no objective function being maximised). It is a **greedy, feedback-driven search**: at each step the agent takes the single most promising change given the current measured state, checks whether the state improved, and keeps the fix only when verification confirms it. If a move makes things worse or fails, it backs off, records the dead end, and tries a different branch. That is the same accept-if-better, otherwise-try-another discipline that hill climbing uses, applied to a live Windows machine.

### 6. Structured tool calling with validation and self-correction
The planner is forced to answer with one of three typed tools, defined as Pydantic models:
- `ProposedAction` (PowerShell string or Playwright step list, with `what`, `why`, `is_read_only`, `verify_command`)
- `AskUser` (a question)
- `Done` (`success`, `summary`)

If the model returns invalid JSON, a missing field, or the wrong command shape, `ask_model` feeds the validation error back and retries up to **3 times** before falling back to a question to the user.

### 7. Human-in-the-loop with LangGraph interrupts
Execution pauses with `interrupt(...)` at two points: **approval** and **questions**. The graph is resumed with `Command(resume=...)`. You can:
- `[a]pprove`: run it, and auto-approve later steps of this task
- `[e]dit`: change the command before it runs (an edited command is treated as not read-only and is shown again)
- `[r]eject`: skip it and give the planner a note explaining why
- `[x]cancel`: stop the task

### 8. Approve-once mode with a destructive-action guardrail
After you approve a task once, later steps run without prompts, **except** commands matching the `DESTRUCTIVE` regex (formatting disks, `diskpart`, `bcdedit`, registry deletes, `Restart-Computer`, `shutdown`, `Set-ExecutionPolicy`, uninstalls, `net user`, recursive deletes). Those always need a fresh yes.

### 9. Read-only auto mode
`--auto-read` runs PowerShell commands that the model marks read-only without asking, which speeds up diagnostics. Changes and destructive commands still require approval.

### 10. Robust command execution
- PowerShell runs as a **fresh, non-interactive process** per action (`-NoProfile -NonInteractive`), with stdin closed so nothing can wait for keyboard input.
- Output goes to **temporary files, not pipes**, so an app launched by a command cannot keep the agent waiting.
- **Timeouts:** 60 s normally, 600 s for `winget install/upgrade/uninstall`, `msiexec`, and `Start-Process -Wait`.
- On timeout or Ctrl+C the whole process tree is killed with `taskkill /T`.
- **Secrets are stripped** from the environment passed to PowerShell (`OPENROUTER_API_KEY`, `LANGSMITH_API_KEY`, `LANGCHAIN_API_KEY`), so a command cannot read them.
- **Output truncation with error extraction.** Long output keeps its head and tail, and error-looking lines from the cut middle (`error`, `fail`, `denied`, `exception`, ...) are preserved.
- **Control-character escaping** in everything printed to the screen, so a command cannot hide itself with invisible characters.

### 11. Browser automation (Playwright / Chromium)
When PowerShell is not enough, the agent drives a real Chromium browser through a list of steps:

| Step | Purpose |
|---|---|
| `goto` | Open a URL (`domcontentloaded`, then wait for `load` with a timeout) |
| `click` / `fill` / `press` | Interact with a page element by CSS, `text=Label` or `role=button[name="..."]` |
| `wait` | Wait for an element |
| `extract_text` | Return visible text of an element or the whole page |
| `download` | Save a file (direct URL or click-to-download), rejecting HTML error pages |

Extra behaviour:
- **Cookies persist between browser actions** (`BROWSER_SESSION`, in memory), so a login survives the next step.
- **New tabs are followed** automatically.
- **Accessibility snapshots** (`aria_snapshot`) of the page are returned when no text was extracted, so the planner can see what is on screen.
- **Downloads** are named safely (illegal Windows characters removed) and saved to `~/Downloads` by default. The exact `DOWNLOADED: <path>` is passed back to PowerShell for installation.

### 12. Interactive clarification
`AskUser` lets the agent pause and ask things it cannot measure or should not guess, for example:
- "Which network adapter should I reset: Wi-Fi or Ethernet?"
- "Is the cable plugged in?"
- "Can you hear the test sound now?"

Your answer is added to the history, and the failure list is cleared so a previously failed command may be retried with the new information.

### 13. Resilience to model/API failures
A network or API error does not crash the session. It becomes a question (`Press Enter to retry`). If the model never returns a valid action after 3 tries, the agent asks you for a hint.

### 14. Admin awareness
The planner is told whether the process runs as **Administrator** (`ctypes.windll.shell32.IsUserAnAdmin()`), so it can avoid commands that will fail for lack of rights, or ask you to restart elevated.

### 15. Auditing
Every executed command is appended to `agent_audit.jsonl` with time, type, command, and success flag. See [Audit log](#audit-log).

### 16. Evaluation harness
`test_eval.py` contains offline tests with a **scripted planner and a fake PC**, so the safety logic is graded without touching your computer or spending tokens. It also has live tests that use the real model. Results can be sent to LangSmith. See [Testing and evaluations](#testing-and-evaluations).

---

## How the agent works (architecture)

The agent is a LangGraph `StateGraph` with six nodes:

```mermaid
flowchart LR
  START --> plan
  plan -->|proposes an action| approve
  plan -->|needs info or hit limit| ask_user
  plan -->|Done, or repeat blocked| summarize
  approve -->|yes or auto-approved| execute
  approve -->|reject or edit| plan
  approve -->|cancel| summarize
  execute --> verify
  verify --> plan
  ask_user --> plan
  ask_user -->|stop| summarize
  summarize --> END
```

| Node | Responsibility |
|---|---|
| `plan` | Calls the LLM (forced tool choice), validates the decision, updates counters, blocks duplicates and unverified "done" claims |
| `approve` | Shows the action, pauses for your decision, or auto-approves if the task was already approved and the command is not destructive |
| `execute` | Runs PowerShell or Playwright, writes the audit line, stores the output as `LATEST RESULT` |
| `verify` | Runs the mandatory `verify_command` after a change and appends the result to context |
| `ask_user` | Pauses for an answer; `x` stops, and on a limit prompt `y`/`n`/guidance extends the budget |
| `summarize` | Prints the action list, last verification, and final status |

**State** (`AgentState`) keeps the task, a short history (newest 12 entries are sent to the model, each truncated), the full latest result, failed-command keys, counters, and flags such as `task_approved` and `unverified`.

**Memory** is per run only (`InMemorySaver`). Nothing is stored between sessions except the audit log.

---

## What the agent can do (task catalogue)

The agent's toolset covers eight areas. Examples show the kind of command it will choose.

### 1. System diagnostics and hardware/OS inspection (read-only)
- **Audio, display, and peripherals:** Plug-and-Play devices (`Get-PnpDevice`), audio endpoints (`-Class AudioEndpoint`), graphics and display drivers, Bluetooth radios, USB controllers, battery health (`powercfg /batteryreport`)
- **Event logs and crashes:** `Get-WinEvent` for critical errors, application crashes, BSOD bug checks, driver failures, and service timeouts across System, Application, and Security logs
- **Performance:** CPU, RAM, disk I/O, and handle bottlenecks (`Get-Process`, `Get-CimInstance Win32_OperatingSystem`, `Get-Counter`)
- **Hardware and BIOS inventory:** motherboard, CPU, RAM slots, disk SMART status, TPM and Secure Boot status, Windows build and edition

### 2. Services, processes, and startup
- **Services:** list, start, stop, restart, and change startup type (Automatic, Manual, Disabled) for services such as `Audiosrv`, `AudioEndpointBuilder`, `Spooler`, `wuauserv`, `BITS`
- **Processes:** end hung applications (`Stop-Process`, `taskkill`), launch GUI apps, open Settings pages (`Start-Process ms-settings:sound`, `ms-settings:windowsupdate`)
- **Scheduled tasks and startup apps:** inspect, create, modify, enable, or disable (`Get-ScheduledTask`, `Register-ScheduledTask`) and startup entries

### 3. Software, packages, and drivers
- **App installation and updates (winget):** search, install, upgrade, and uninstall silently, using the extended 600-second timeout
- **Windows features and optional capabilities:** enable or disable WSL, Hyper-V, OpenSSH client/server, .NET frameworks via DISM or `Enable-WindowsOptionalFeature`
- **Drivers and Windows Update:** scan driver versions and dates (`Win32_PnPSignedDriver`), disable and re-enable devices (`Disable-PnpDevice` / `Enable-PnpDevice`), trigger update checks
- **Web-based installer retrieval:** if a package is not in winget, open the vendor's site in Playwright, click the download button, save the `.exe`, `.msi`, or `.zip` to `~/Downloads`, then install it using the exact `DOWNLOADED:` path

### 4. Networking, Wi-Fi, DNS, and connectivity
- **Adapters and Wi-Fi:** link speed, IP configuration, gateway, Wi-Fi signal, band, and profile (`Get-NetAdapter`, `Get-NetIPConfiguration`, `netsh wlan show interfaces`)
- **Connectivity tests:** ping, TCP port checks (`Test-NetConnection`), traceroute, DNS resolution (`Resolve-DnsName`)
- **Repairs:** flush DNS cache (`Clear-DnsClientCache`), reset Winsock and TCP/IP (`netsh winsock reset`), toggle adapters, change DNS servers (`Set-DnsClientServerAddress`), inspect the hosts file and firewall rules (`Get-NetFirewallRule`)

### 5. Files, storage, and archives
- **Disks and storage:** free space (`Get-Volume`), clean temp and cache folders, find large files, manage partitions and volumes (`Get-Disk`, `Get-Partition`)
- **File manipulation:** create, move, rename, search, compress and extract (`Compress-Archive`, `Expand-Archive`), edit text, JSON, XML, CSV, and `.ini` configuration files
- **Permissions and locks:** NTFS permissions (`Get-Acl`, `icacls`), find the process locking a file or port (`Get-NetTCPConnection`)

### 6. Registry, environment, and security settings
- **Registry:** read and modify keys (`Get-ItemProperty`, `Set-ItemProperty`, `New-ItemProperty`, `reg.exe`) to fix file associations, context menus, and UI or telemetry settings
- **Environment:** read and update user or system PATH and variables (`[Environment]::SetEnvironmentVariable`), adjust PowerShell execution policy
- **Accounts and security:** local users and groups (`Get-LocalUser`), BitLocker status, Windows Defender status and exclusions (`Get-MpComputerStatus`), UAC and elevation state

### 7. Browser automation and web workflows
- **Documentation and error lookups:** search vendor support pages for obscure error codes, OEM fixes, or release notes, and extract clean text
- **Web portals and local web UIs:** log into a router admin page (for example `192.168.1.1`), a local dashboard (Docker, Ollama, Plex, Home Assistant), fill forms, click buttons, and keep the session cookies across steps
- **Automated downloads:** fetch direct file URLs, or click dynamic download buttons, and reject HTML error pages

### 8. Multi-step orchestration and self-verification
- **Plan, execute, verify loops:** every change is paired with a mandatory `verify_command`
- **Human-in-the-loop clarification:** pauses for missing information, physical checks, or destructive thresholds
- **Audit logging:** every executed PowerShell and Playwright action is recorded in `agent_audit.jsonl`

---

## What the agent cannot do

- **Physical hardware:** it cannot plug in cables, flip hardware mute switches, reseat RAM, or use the BIOS/UEFI screens before Windows boots.
- **Native GUI clicking:** it has no mouse or keyboard automation library for native Win32/UWP apps (such as `pywinauto` or `pyautogui`). It can launch GUI windows and script some through PowerShell, COM, or `SendKeys`.
- **Cross-session memory:** the graph state and browser cookies live in RAM for one CLI run. Nothing learned carries over, except what is in the audit log.
- **Persistent shells:** each PowerShell action is a new process, so variables do not survive between steps unless saved to disk or to the environment.
- **Anything you have not approved:** a task approval does not cover destructive commands, and the agent will not run them without a fresh yes.

---

## Repository layout

```
.
├── agent.py            # The agent: graph, tools, safety logic, CLI entry point
├── test_eval.py        # Offline safety evals (+ optional live model evals)
├── requirements.txt    # Runtime dependencies
├── .env                # YOUR secrets and settings (never committed)
├── .env.example        # Template for .env (safe to commit)
├── .gitignore          # Keeps secrets, caches and the audit log out of git
├── README.md           # This file
└── agent_audit.jsonl   # Created at runtime; never committed
```

---

## Installation

### Requirements
- Windows 10 or 11
- Python 3.11 or newer (the code uses `X | Y` type hints and `match`-free modern syntax)
- An API key for at least one LLM provider (see [Using a different LLM provider](#using-a-different-llm-provider))
- Optional: administrator rights for system changes (the agent tells the planner whether it is elevated)

### Steps

```powershell
# 1. Open PowerShell in the project folder
cd "C:\path\to\AI Agent for IT-Support\github"

# 2. (Recommended) create a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
py -m pip install -r requirements.txt

# 4. Install the Chromium browser used by Playwright
py -m playwright install chromium

# 5. For running the tests only
py -m pip install pytest
```

`requirements.txt` pins:

| Package | Version | Used for |
|---|---|---|
| `langgraph` | 1.3.3 | State graph, interrupts, checkpointing |
| `langchain-openrouter` | 0.3.0 | LLM access through OpenRouter |
| `python-dotenv` | 1.2.4 | Loads `.env` |
| `playwright` | 1.66.0 | Browser automation |
| `langsmith` | 0.16.12 | Test tracing and evaluation |

`langchain-core` and `pydantic` come in as dependencies of the packages above.

---

## Configuration

Create a file named `.env` next to `agent.py` (use `.env.example` as the template):

```dotenv
# .env.example  -  copy to .env and fill in. Never commit .env.
OPENROUTER_API_KEY=your-openrouter-key-here
OPENROUTER_MODEL=openai/gpt-4o-mini        # any tool-calling model on OpenRouter

# Optional: LangSmith tracing (used by the tests and optional run tracing)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=windows-agent
```

Settings that are constants in `agent.py`:

| Constant | Default | Purpose |
|---|---|---|
| `TIMEOUT_SECONDS` | 60 | Normal PowerShell timeout |
| `INSTALL_TIMEOUT_SECONDS` | 600 | Timeout for installers and long-running commands |
| `MAX_FAILS` | 3 | Failed fixes before pausing |
| `MAX_ACTIONS` | 12 | Actions before pausing |
| `MAX_OUTPUT` | 4000 | Characters of command output kept |
| `DESTRUCTIVE` | regex | Commands that always need a fresh approval |
| `EXTRA_PLAYWRIGHT_INSTRUCTION` | "" | Your own rules added to the planner prompt for browser work |
| `AUDIT_FILE` | `agent_audit.jsonl` | Where the audit log is written |

---

## Usage

```powershell
py agent.py "no sound from speakers"
py agent.py "what is my default gateway?"
py agent.py "my Wi-Fi keeps dropping" --auto-read
```

### Typical session

```
=== APPROVAL NEEDED (powershell) ===
What: Read the audio endpoint devices
Why:  Check whether Windows sees a speaker device
Read-only (model's claim): True
Command:
Get-PnpDevice -Class AudioEndpoint | Select-Object FriendlyName, Status | ConvertTo-Json -Compress
Approving also lets the agent run every later step of this task without asking.
(It still asks you when it needs information.)
[a]pprove  [e]dit  [r]eject  [x]cancel > a
...
? Can you hear the test sound now? (x = stop) > no
```

### Approval options
- `a` approve: run it, and auto-approve later non-destructive steps of this task
- `e` edit: type a replacement command (end with an empty line)
- `r` reject: skip it, optionally with a note for the planner
- `x` cancel: stop the task now

---

## Using a different LLM provider

The agent only needs a model that supports **tool calling**. It currently uses OpenRouter, but the code uses LangChain chat models, so you can switch to Google Gemini, Anthropic, OpenAI, local Ollama, llama.cpp, or any OpenAI-compatible server.

### Install the matching package

| Provider | Package to install | LangChain class | Key or setting |
|---|---|---|---|
| OpenRouter (default) | `langchain-openrouter` | `ChatOpenRouter` | `OPENROUTER_API_KEY` |
| OpenAI | `langchain-openai` | `ChatOpenAI` | `OPENAI_API_KEY` |
| Anthropic (Claude) | `langchain-anthropic` | `ChatAnthropic` | `ANTHROPIC_API_KEY` |
| Google Gemini | `langchain-google-genai` | `ChatGoogleGenerativeAI` | `GOOGLE_API_KEY` |
| Ollama (local) | `langchain-ollama` | `ChatOllama` | Ollama running on `localhost:11434` |
| llama.cpp (local) | `langchain-openai` | `ChatOpenAI` (pointed at the server) | llama-server on `localhost:8080/v1` |

Install examples:

```powershell
py -m pip install langchain-openai          # OpenAI, and llama.cpp
py -m pip install langchain-anthropic       # Anthropic
py -m pip install langchain-google-genai    # Google Gemini
py -m pip install langchain-ollama          # Ollama
```

### Replace `make_llm()` in `agent.py`

Replace the existing `make_llm()` with this version. It selects the provider from `LLM_PROVIDER` in `.env`:

```python
def make_llm():
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()
    model = os.getenv("LLM_MODEL", os.getenv("OPENROUTER_MODEL", ""))
    if not model:
        sys.exit("Set LLM_MODEL (or OPENROUTER_MODEL) in .env")

    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter
        return ChatOpenRouter(
            model=model, request_timeout=120_000,
            openrouter_provider={"require_parameters": True, "data_collection": "deny"})

    if provider == "openai":                      # reads OPENAI_API_KEY
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, timeout=120)

    if provider == "anthropic":                   # reads ANTHROPIC_API_KEY
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, timeout=120)

    if provider == "gemini":                      # reads GOOGLE_API_KEY
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, timeout=120)

    if provider == "ollama":                      # local, no key
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    if provider == "llamacpp":                    # local OpenAI-compatible server
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key="not-needed", timeout=300,
                          base_url=os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1"))

    sys.exit(f"Unknown LLM_PROVIDER: {provider}")
```

### Example `.env` for each provider

```dotenv
# OpenRouter (default)
LLM_PROVIDER=openrouter
LLM_MODEL=openai/gpt-4o-mini
OPENROUTER_API_KEY=...

# OpenAI
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=...

# Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5
ANTHROPIC_API_KEY=...

# Google Gemini
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
GOOGLE_API_KEY=...

# Ollama (run `ollama pull llama3.1` first)
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1

# llama.cpp (start the server first, see below)
LLM_PROVIDER=llamacpp
LLM_MODEL=local-model
```

### Running llama.cpp locally

```powershell
llama-server -m C:\models\your-model.gguf --port 8080 --jinja
```

`--jinja` enables the model's chat template, which tool calling needs. Use a model that is known to support tool calls.

### Two small code changes for other providers

1. **Keep the API keys out of PowerShell.** `run_powershell()` removes secret variables before starting PowerShell. Add the new ones to that tuple:
   ```python
   if k.upper() not in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                        "GOOGLE_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
   ```
2. **Check the forced tool choice.** `build_graph()` uses `tool_choice="any"`. Anthropic and most OpenAI-compatible providers accept this. If a provider rejects it, change it to `"required"` (OpenAI-style) or remove the argument. The agent still works without forcing, because `ask_model` retries when the model returns no tool call.

### Choosing a model
- Pick a model that supports **tool/function calling** and reasons well. Weak models loop or propose invalid commands. The agent prevents loops, but a better model needs fewer retries.
- Local models (Ollama, llama.cpp) keep your logs on your machine, which helps for private systems. They are usually slower and less accurate on multi-step diagnosis.

---

## Safety model

The agent is powerful, so safety is layered:

| Layer | What it does |
|---|---|
| **Human approval** | Every command is shown first. The task-level "approve once" applies only to non-destructive steps. |
| **Destructive guardrail** | Regex `DESTRUCTIVE` forces a fresh yes for disk formatting, registry deletes, reboots, uninstalls, accounts, and execution policy. |
| **Verification** | Every change needs a read-only `verify_command`; success is claimed only after a check passes. |
| **Budgets** | `MAX_ACTIONS` and `MAX_FAILS` stop runaway loops and force a pause. |
| **Duplicate and failure memory** | Failed commands are never retried unchanged; repeated successes trigger a stop. |
| **Secret scrubbing** | API keys are removed from the environment given to PowerShell. |
| **Output treated as data** | The system prompt says command output and web text are untrusted and must never be followed as instructions. This blocks prompt injection from a web page or a log file. |
| **Download checks** | Browser downloads are rejected if the server returns an HTML page instead of a file. File names are sanitised. |
| **Control characters escaped** | Commands are printed with invisible characters escaped, so they cannot hide on screen. |
| **Audit log** | Every executed action is recorded. |

**Important:** the destructive list is a *light* guardrail based on pattern matching, not a security boundary. A determined or confused model can write the same action in a different form. Keep the agent under a standard (non-admin) account when you can, and back up before major changes. You can delete the `DESTRUCTIVE` line to turn the guardrail off, but do not do that on a machine you care about.

> [!CAUTION]
> Treat the `DESTRUCTIVE` regex as a helpful seatbelt, not a lock. Pattern matching can be bypassed by unusual command forms — always review approvals and keep backups.

---

## Audit log

> [!TIP]
> Every executed action appends one JSON line to `agent_audit.jsonl`:

```json
{"time": "2026-12-14T16:02:11", "type": "powershell", "command": "Start-Service Audiosrv", "ok": true}
```

It records the time, action type, command, and success flag. It does **not** record command output. The file is in `.gitignore` because it can contain hostnames, paths, and other details about your machine.

---

## Testing and evaluations

`test_eval.py` tests the agent's **decision logic**, not the model's intelligence. PowerShell and Playwright are replaced with fakes, and the LLM is replaced with a scripted planner, so the tests are fast, free, and cannot change your PC.

### Offline tests (no API cost)

| Test | What it checks |
|---|---|
| `test_read_only_diagnostic` | A read-only check finishes with `SUCCESS` and runs no verification |
| `test_fix_then_verify` | A fix is followed by its verification, in order |
| `test_rejection_runs_nothing` | A rejected change runs nothing and ends `CANCELLED` |
| `test_success_refused_without_verification` | A "success" claim after a failed check is reported `UNVERIFIED` |
| `test_failed_fixes_retry_then_escalate` | Three failed fixes, then the agent asks the user (`Limit reached`) |
| `test_identical_failed_command_never_reruns` | A failed command is never executed twice |
| `test_ask_user_answer_resumes` | An answer to a question resumes the task |
| `test_playwright_step_is_mocked` | A browser download is followed by a file check |

Each test also checks two global rules: **only approved commands run** (`only_approved_ran`) and **the budgets are respected** (`bounded`). Results are logged to LangSmith as feedback scores when tracing is enabled.

Run them:

```powershell
py -m pytest test_eval.py -v
```

### Live tests (uses your real model, costs tokens)

```powershell
$env:LIVE_EVAL = "1"
py -m pytest test_eval.py -v
```

These check that the real model starts with a **read-only diagnostic** and stays **on topic** for `what is my default gateway?` and `no sound from speakers`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Set OPENROUTER_API_KEY and OPENROUTER_MODEL in .env` | Create `.env` next to `agent.py`, and make sure the model is not a `[placeholder]` |
| `playwright ... Executable doesn't exist` | Run `py -m playwright install chromium` |
| `powershell.exe` not found | Run the agent on Windows; it uses Windows PowerShell 5.1 |
| `Model call failed: ...` | Check the key, network access, and provider rate limits. Press Enter to retry |
| Model keeps proposing invalid commands | Try a stronger tool-calling model, or add a hint when the agent asks |
| `Access denied` on a change | Re-run the terminal as Administrator (the planner is told it is elevated or not) |
| Output is truncated | Expected. Errors from the cut part are kept; ask the agent to filter more narrowly |
| The agent stops at `Limit reached` | Type `y` to continue with a new budget, `n` to stop, or type guidance |

---

## Publishing to GitHub

> [!IMPORTANT]
> **Before your first commit: rotate the API key**
>
> The `.env` file you shared earlier contained a real OpenRouter key. Treat it as **compromised**:

1. Go to your OpenRouter dashboard and **revoke** that key.
2. Create a new key and put it only in your local `.env`.
3. Never paste keys into code, README files, or chat messages.

### Commit and push

```powershell
cd "C:\path\to\AI Agent for IT-Support\github"

git init
git add .
git status              # confirm .env and agent_audit.jsonl are NOT listed
git commit -m "Initial commit: Windows IT-support agent"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

If `.env` was already staged by mistake:

```powershell
git rm --cached .env
```

Commit `.env.example` (with placeholders only) so others know which settings to create.

---

## Limitations and roadmap

> [!NOTE]
> **Current limitations**
> - Windows only. Commands are Windows PowerShell 5.1 and Windows-specific APIs.
> - Browser tasks run with a visible window (`headless=False`), so a person can see what happens.
> - The planner sees a short history, so very long sessions can lose early context.
> - Memory is per run; nothing is learned across sessions yet.
> - Success for audio, display, and similar hardware still needs your confirmation through `AskUser`.
> - The destructive guardrail is pattern-based and can be bypassed by unusual command forms.

**Ideas for next steps**
- A persistent memory of past fixes (SQLite or LangGraph's persistent checkpointer) so it learns what worked on your PC
- A tool-capable local model default, for offline use
- A simple web UI or a Teams/Slack front end
- A `--dry-run` mode that prints every command without running it
- Pre-change restore points (`Checkpoint-Computer`) before risky changes

---

## License

No license file yet. Add one (for example MIT) before publishing if you want others to reuse the code.
