# JO AI

JO AI is a local-first Windows desktop assistant with a floating notch-style
UI. It combines a local GenieX model server, text chat, Windows speech
recognition, and Windows UI Automation (UIA).

> **Current status:** JO AI does not currently stream live microphone audio or
> desktop video to its model. It captures one spoken command at a time and
> sends text to GenieX. Desktop actions now move the physical OS pointer at a
> configurable speed, observe system-wide user input for takeover, and can
> show multi-target annotations. The local configuration selects
> `qualcomm/Qwen3-4B-Instruct-2507`; a local chat smoke test returned `OK`.
> See
> [Current capabilities](#current-capabilities) and
> [Qwen3-Omni migration](#qwen3-omni-migration).

## Contents

- [Architecture](#architecture)
- [Run the current app](#run-the-current-app)
- [Current capabilities](#current-capabilities)
- [Model recommendation](#model-recommendation)
- [GenieX compatibility](#geniex-compatibility)
- [Qwen3-Omni migration](#qwen3-omni-migration)
- [Expected changes after migration](#expected-changes-after-migration)
- [Validation checklist](#validation-checklist)
- [Relevant source files](#relevant-source-files)

## Architecture

The current request path is:

```text
Text input OR one-shot microphone capture
                  |
                  v
        JOApp.handle_request()
          |                 |
          |                 +--> Windows UIA: inspect active-window controls
          |                       and execute supported actions
          v
   GenieX OpenAI-compatible local chat endpoint
   http://127.0.0.1:18181/v1/chat/completions
   SSE streaming when the UI supplies on_delta; text messages only
```

The capsule runs the Qt UI on the main thread. Model and speech requests run
on its worker thread. Desktop actions use the currently active window's
accessible UIA controls; the action executor previews and approves a bounded
plan before running it.

## Run the current app

### Requirements

- Windows ARM64 is the project's current target; `pyproject.toml` requires
  Python 3.12 or newer.
- GenieX CLI and a model that GenieX can load.
- The Python environment needs the app's runtime packages, including PySide6
  and `pynput`. Desktop UIA requires `pywin32` and `uiautomation`; active-window
  screenshots also use Pillow.
- Windows speech recognition requires a microphone and the Windows
  `System.Speech` recognition components. TTS uses Windows SAPI.

The current `pyproject.toml` does not declare the runtime packages as project
dependencies. Use an environment where those packages and GenieX are already
installed.

### Check and start

From the project root:

```powershell
python scripts/doctor.py
```

Start GenieX in a separate terminal:

```powershell
geniex serve
```

Then launch the capsule:

```powershell
python scripts/run_capsule.py
```

Use the configured global hotkey (Ctrl+J by default) to show or hide the
capsule. The model ID, workspace, voice permissions, action speed, and other
settings are saved in the local JO AI configuration.

## Current capabilities

| Area | Current behavior |
|---|---|
| Capsule UI | Always-on-top floating notch with 6 dock presets or a remembered dragged position, optional auto-hide edge tab, expandable streaming chat, message queue while busy, system-tray controls, and global show/hide hotkey. |
| Text chat | Streams replies token-by-token from the local GenieX chat endpoint into a live bubble; falls back to a complete reply when streaming is unavailable. |
| Voice input | Captures one utterance through Windows `System.Speech`; sends the recognized text after capture finishes. It is not a continuous audio stream. |
| Spoken responses | Optional Windows SAPI text-to-speech. This is separate from model-generated streaming speech. |
| Screen awareness | `/vision [question]` captures the desktop in memory, scales it to at most 1920×1080, and sends one image to a selected GenieX VLM over a loopback-only endpoint. The image is not saved by this feature. This is on-demand analysis, not a live video stream. `/screen` remains an active-window screenshot-to-file command. |
| Desktop actions | Click, type, and scroll supported UIA controls. Targets must be visible, enabled, and resolvable by name/runtime ID. When UIA cannot resolve a control (Electron/custom-rendered UIs), the local VLM can locate it visually on a real screenshot and JO AI clicks/types/scrolls at the validated on-screen position, reporting that the UI effect is unverified. Disable with `visual_grounding = false`. |
| Plans and approval | Multi-step plans are limited to five actions. UI-changing actions require one approval for the plan; execution stops after a failed step. |
| Stop/cancel | The Stop control can cancel listening or prevent later plan steps from running. A synchronous UIA call already in progress is not preempted. |
| Cursor | The visible cursor animation moves the physical OS pointer to the target before UIA acts. Slow, balanced, and fast cursor speeds are configurable. UIA performs the click/type/scroll operation; the pointer animation itself does not synthesize clicks. |
| Guidance | Highlights up to eight validated, visible UIA targets with numbered labels, rectangles, and arrows. `locate_element` can also highlight a control the VLM finds visually when UIA cannot see it. The transparent overlay does not intercept mouse input; clear it from the tray menu or with Stop/Escape. |
| User takeover | While a task is active, system-wide physical keyboard and mouse input pauses/yields the task; injected agent input is ignored. User input during cursor travel interrupts that movement before the UIA action. A synchronous UIA call already in progress cannot be preempted. |
| Action speed | Deliberate, balanced, and fast settings change inter-action delay. Cursor speed is a separate setting that changes physical pointer travel duration. Neither setting changes model inference speed. |

The capsule streams model output over SSE when available (`chat_stream`);
the console path and action planning still use non-streaming `chat()`.
Image input is supported only
when the selected GenieX model ID is a VLM. Use `/vision [question]` for
explicit, one-shot desktop analysis; screenshots are sent only to a
loopback GenieX endpoint and are not added to chat history or written to disk.
The current speech flow waits for one recognition result before calling the
normal text request handler.

## Model recommendation

For the requested live multimodal experience, the recommended model to
evaluate is **Qwen/Qwen3-Omni-30B-A3B-Instruct**:

- The model is described as accepting text, audio, images, and video.
- The Instruct variant includes the Thinker and Talker components and supports
  text and audio output.
- The Qwen project describes low-latency, real-time audio/video interaction
  and streaming responses.
- It is a 30B-total-parameter mixture-of-experts model with about 3B active
  parameters per token. The active count does not mean the complete weights
  need only 3B-model storage or memory.

Official references:

- [Qwen3-Omni model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [Qwen3-Omni source and local inference guidance](https://github.com/QwenLM/Qwen3-Omni)

Qwen3-Omni is a **model**, not a complete desktop-control application. JO AI
still needs to capture and send audio/video, receive streaming events, call
desktop tools safely, and display responses and annotations.

## GenieX compatibility

GenieX on this machine reported that it can load **GGUF (llama.cpp)** and
**QAIRT (Qualcomm AI Hub)** models. Pulling
`Qwen/Qwen3-Omni-30B-A3B-Instruct` from Hugging Face failed because GenieX
could not find a loadable model manifest. Do not retry that pull expecting it
to enable Omni audio/video.

Check models available for the current device with:

```powershell
geniex model list
```

The current device's list included Qwen3-VL models, but not Qwen3-Omni. A VLM
can provide visual model capability only when the runtime and JO AI adapter
pass images; it does not, by itself, provide continuous audio/video streaming.

### Current model status

The local GenieX cache includes `qualcomm/Qwen3-4B-Instruct-2507` (3.0 GiB,
W4A16) and `qualcomm/Qwen3-VL-4B-Instruct` (4.1 GiB, W4A16). A local
synthetic-image smoke test using the VLM returned the expected image text. The
saved JO AI configuration selects the VLM by default, though a previous saved
model choice can override it. A fresh
configuration without a saved `model_id` still falls back to
`ai-hub-models/Qwen3-0.6B` from `Config.DEFAULT_CONFIG`.

The GenieX adapter supports one-shot image content for VLM model IDs. It
remains non-streaming and cannot consume continuous audio/video.

## Qwen3-Omni migration

Keep the model endpoint local if microphone and screen data must remain on the
device. First verify that the chosen runtime supports Qwen3-Omni on the target
hardware and exposes a local real-time audio/video interface. Qwen's
Transformers and vLLM instructions are not evidence that the model will run
on this Windows ARM64 / GenieX setup; hardware and runtime compatibility must
be tested before implementation depends on it.

### Required application changes

1. **Select and validate the runtime**
   - Choose a local inference runtime that loads the exact Qwen3-Omni Instruct
     model and supports its audio/video input and streaming output.
   - Confirm supported OS, accelerator, model precision, memory use, audio
     format, video-frame format, and transport protocol.
   - Keep GenieX as an optional text-model backend if desired; do not make the
     Omni backend pretend to be a text-only GenieX endpoint.

2. **Add a real-time model adapter**
   - Introduce an adapter/session interface for opening and closing a live
     session, sending timestamped audio chunks and video frames, and receiving
     partial text, audio, tool calls, errors, and completion/cancellation
     events.
   - Keep the existing `ModelAdapter.chat()` path for ordinary text requests.
   - Add timeouts, explicit connection errors, bounded buffering, and clean
     cancellation. Do not silently fall back to text-only behavior when
     streaming is unavailable.

3. **Capture microphone audio continuously**
   - Replace the one-shot `System.Speech` recognition path for live mode with
     microphone capture that emits chunks in the format expected by the local
     runtime.
   - Add clear listening/streaming status, device and permission handling,
     mute/stop controls, and resource cleanup on error or app exit.
   - Keep typed input available during a voice session and define how typed
     instructions interrupt or supplement the current turn.

4. **Capture the desktop as a live video source**
   - Capture the selected screen/desktop at a configured rate and resolution,
     timestamp frames, and forward them only to the chosen local model
     service.
   - Add an explicit screen-sharing permission and an unmistakable
     on/off indicator. Stop frame capture immediately when the user ends the
     session.
   - Bound frame queues and drop stale frames rather than allowing latency to
     grow without limit.

5. **Replace request/response orchestration with a streaming loop**
   - Consume partial model output while audio/video capture continues.
   - Let the user switch between speaking and typing while work is in
     progress.
   - Refresh screen context after actions and allow the model to revise its
     next action from the new observation.
   - Preserve structured tool calls; never execute arbitrary prose as an
     action.

6. **Continue hardening desktop control and user takeover**
   - Keep UIA as the preferred target mechanism where controls are accessible.
     A visual-grounding path now exists (`vision/grounding.py`): the local VLM
     returns a bounding box on a real screenshot, the box is validated and
     mapped to screen coordinates, and results are reported as visually
     located with unverified UI effect. Continue reviewing its accuracy and
     failure modes; the model still cannot invent unverified targets.
   - JO AI now animates the physical OS pointer at a configurable speed and
     monitors system-wide physical keyboard/mouse input while a task is active.
     Continue testing takeover across real applications and display setups.
   - User activity interrupts cursor travel and pauses later actions, but
     cannot preempt a synchronous UIA call already in progress. Improve
     cancellation around blocking calls without risking partial actions.
   - Make Stop/cancel interrupt capture and model streaming immediately and
     prevent subsequent actions. Check cancellation between actions and
     around any potentially blocking call.

7. **Validate and extend on-screen guidance**
   - The guide overlay now supports up to eight validated UIA targets with
     numbered labels, rectangles, and arrows; it is mouse-transparent.
   - Continue validating target freshness, multi-monitor bounds, clearing
     behavior, and use with real applications. Annotations are currently
     grounded in accessible UIA controls, not arbitrary model-supplied pixels.

8. **Retain explicit safety boundaries**
   - Keep microphone and screen permissions separate and visible.
   - Require approval for consequential UI actions, messages, file deletion,
     commands, and other high-impact operations. Show the user the specific
     action before it is performed.
   - Ensure an action plan cannot exceed configured limits and that denial,
     model errors, disconnects, and action failures stop the plan.
   - Avoid persisting raw microphone audio or desktop video by default.
     Document any transcripts, screenshots, or action history that are saved.

9. **Test the whole path**
   - Unit-test audio chunking, video timestamps, partial responses, mixed
     text/voice input, cancellation, device loss, and reconnect behavior.
   - Test that permissions gate capture, Stop ends capture, and user activity
     blocks the next agent action.
   - Test UIA targets and visual targets separately, including ambiguous,
     off-screen, disabled, and inaccessible controls.
   - Run an end-to-end test against the actual local runtime on the target
     machine; mocked streaming tests alone cannot verify latency or hardware
     compatibility.

## Expected changes after migration

If a compatible local runtime and all application changes are in place:

- JO AI can receive microphone chunks and screen frames during the same
  session, rather than waiting for a single utterance and sending text only.
- The assistant can produce partial responses and be steered with speech or
  text while it works.
- Screen context can be refreshed continuously or after each action, enabling
  visual interaction with controls that do not expose UIA metadata.
- A real cursor and system-wide user-activity detection can make user
  takeover immediate, if implemented and validated.
- The overlay can communicate progress with annotations beyond the current
  target highlight.

These are capabilities the integrated system can aim for, **not guarantees
from the model alone**. Results depend on the local runtime, device hardware,
latency, app accessibility, and the correctness of JO AI's tool layer.
Some secure, elevated, custom-rendered, or inaccessible apps may still not be
automatable.

Expect increased CPU/GPU/NPU, memory, and power use while audio/video
streaming is active. The model weights may require substantial storage and
memory even though the model is MoE. Measure real latency on the target
device; the current `fast` action delay is not a model-speed benchmark.

## Validation checklist

- [ ] Confirm the local runtime loads the selected Omni model on the target
  device.
- [ ] Confirm local audio/video streaming works without sending media to a
  third-party service.
- [ ] Verify explicit microphone and screen permission indicators.
- [ ] Verify live voice and typed steering in the same session.
- [ ] Verify Stop, cancellation, and user takeover during model output,
  cursor movement, and between desktop actions.
- [ ] Verify model targets are grounded in current screen observations.
- [ ] Verify approval and fail-closed behavior for consequential actions.
- [ ] Verify annotations clear on Stop and do not intercept mouse input;
  validate multi-monitor target bounds.
- [ ] Measure end-to-end latency and resource use on real applications.

## Relevant source files

- `scripts/run_capsule.py` - Qt capsule startup, GenieX setup, and approval UI.
- `src/jo_ai/app.py` - request routing, voice entry point, UIA context, and
  action planning.
- `src/jo_ai/models/geniex_adapter.py` - local GenieX text and one-shot VLM
  adapter.
- `src/jo_ai/voice/stt.py` - current one-shot Windows speech recognition.
- `src/jo_ai/voice/tts.py` - Windows SAPI speech output.
- `src/jo_ai/desktop_uia.py` - Windows UI Automation inspection and actions.
- `src/jo_ai/actions.py` - bounded plans, approval checks, and action
  execution.
- `src/jo_ai/ui/floating_bar.py` - notch UI, voice controls, Stop, and cursor
  dispatch.
- `src/jo_ai/ui/cursor_overlay.py` - animated physical OS pointer.
- `src/jo_ai/ui/guide_overlay.py` - click-through, multi-target screen
  annotations.
- `src/jo_ai/agent/input_monitor.py` - system-wide physical input observer
  used for task takeover.
- `src/jo_ai/agent/task_control.py` - task cancellation and pause state.
- `src/jo_ai/agent/config.py` - saved local settings and action delays.
