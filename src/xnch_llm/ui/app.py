import json
from pathlib import Path
from typing import Any, Protocol, cast

import gradio as gr


def _daemon_error(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if response is None:
        return str(exc)
    detail = ""
    code = ""
    try:
        payload = response.json()
        detail = payload.get("error") or payload.get("detail") or ""
        code = payload.get("code") or ""
    except Exception:  # noqa: BLE001 - non-JSON error body
        detail = ""
    message = f"{detail} (HTTP {response.status_code})" if detail else str(exc)
    if response.status_code == 507:
        message += " - not enough free VRAM: deactivate the active stack first (Settings tab)"
    elif code == "model_not_loaded":
        message += " - load a stack or model first (Settings tab)"
    return message


class StackClient(Protocol):
    def status(self) -> dict[str, Any]: ...
    def stacks(self) -> dict[str, Any]: ...
    def activate(self, stack_id: int) -> dict[str, Any]: ...
    def deactivate(self) -> dict[str, Any]: ...
    def load(self, name: str) -> dict[str, Any]: ...
    def unload(self, name: str) -> dict[str, Any]: ...
    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        use_rag: bool = False,
        server_tools: bool = False,
    ) -> dict[str, Any]: ...
    def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> dict[str, Any]: ...
    def transcribe(self, path: str | Path) -> dict[str, Any]: ...
    def media_image(self, prompt: str, steps: int = 4, model: str | None = None) -> dict[str, Any]: ...
    def media_video(self, prompt: str, steps: int = 4, model: str | None = None) -> dict[str, Any]: ...
    def models(self) -> dict[str, Any]: ...
    def enhance_prompt(self, prompt: str, seed: int | None = None) -> dict[str, Any]: ...
    def edit_image(self, path: Any, prompt: str, **params: Any) -> dict[str, Any]: ...
    def animate_image(self, path: Any, prompt: str, **params: Any) -> dict[str, Any]: ...
    def fetch(self, url_path: str) -> Any: ...
    def security(self, query: str, code: str | None = None, auto_load: bool = False) -> dict[str, Any]: ...
    def webui(
        self,
        prompt: str,
        framework: str = "html",
        component: str = "page",
        auto_load: bool = False,
    ) -> dict[str, Any]: ...


def _media_choices(client: StackClient) -> list[str]:
    try:
        models = client.models()
    except Exception:  # noqa: BLE001 - daemon may be down when the UI starts
        return []
    return [name for name, spec in models.items() if spec.get("kind") == "diffusers"]


def build_ui(client: StackClient) -> gr.Blocks:
    def refresh_status() -> str:
        return json.dumps(client.status(), indent=2)

    def stacks_df() -> list[list[Any]]:
        data = client.stacks()
        return [[s["id"], s["name"], s["users"], len(s["models"])] for s in data["stacks"]]

    def activate(stack_id: float) -> str:
        return json.dumps(client.activate(int(stack_id)), indent=2)

    def deactivate() -> str:
        return json.dumps(client.deactivate(), indent=2)

    def load_model(name: str) -> str:
        return json.dumps(client.load(name), indent=2)

    def unload_model(name: str) -> str:
        return json.dumps(client.unload(name), indent=2)

    def send_chat(
        message: str, history: list[dict[str, str]], web: bool
    ) -> tuple[list[dict[str, str]], str]:
        if not message.strip():
            return history, ""
        try:
            reply = client.chat([{"role": "user", "content": message}], server_tools=web)
            assistant = reply["content"]
        except Exception as exc:  # noqa: BLE001 - surface any daemon error in the chat
            assistant = f"error: {_daemon_error(exc)}"
        return history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": assistant},
        ], ""

    def speak(text: str, voice: str, speed: float) -> str | None:
        if not text.strip():
            return None
        try:
            reply = client.synthesize(text, voice=voice, speed=float(speed))
            return str(client.fetch(reply["url"]))
        except Exception as exc:
            raise gr.Error(f"TTS failed: {_daemon_error(exc)}") from exc

    def transcribe(path: Any) -> str:
        if not path:
            return ""
        try:
            return str(client.transcribe(path)["text"])
        except Exception as exc:
            raise gr.Error(f"STT failed: {_daemon_error(exc)}") from exc

    def security_query(query: str, code_path: Any, auto_load: bool) -> str:
        if not query.strip():
            return ""
        code = Path(code_path).read_text() if code_path else None
        try:
            return str(client.security(query, code=code, auto_load=auto_load)["content"])
        except Exception as exc:
            raise gr.Error(f"security query failed: {_daemon_error(exc)}") from exc

    def webui_generate(prompt: str, framework: str, component: str, auto_load: bool) -> str:
        if not prompt.strip():
            return ""
        try:
            reply = client.webui(
                prompt, framework=framework, component=component, auto_load=auto_load
            )
            return str(reply["code"])
        except Exception as exc:
            raise gr.Error(f"webui generation failed: {_daemon_error(exc)}") from exc

    def enhance(prompt: str, seed: float | None) -> tuple[str, str, float | None]:
        if not prompt.strip():
            return prompt, "", seed
        try:
            reply = client.enhance_prompt(
                prompt, seed=int(seed) if seed is not None else None
            )
        except Exception as exc:
            raise gr.Error(f"prompt enhancement failed: {_daemon_error(exc)}") from exc
        return reply["positive"], reply["negative"], reply["seed"]

    def edit_media(path: Any, prompt: str, strength: float, seed: float | None) -> Any:
        if not path or not prompt.strip():
            return None
        params: dict[str, Any] = {"strength": float(strength)}
        if seed is not None:
            params["seed"] = int(seed)
        try:
            reply = client.edit_image(path, prompt, **params)
            return str(client.fetch(reply["url"]))
        except Exception as exc:
            raise gr.Error(f"edit failed: {_daemon_error(exc)}") from exc

    def animate_media(path: Any, prompt: str, steps: float, seed: float | None) -> Any:
        if not path or not prompt.strip():
            return None
        params: dict[str, Any] = {"steps": int(steps)}
        if seed is not None:
            params["seed"] = int(seed)
        try:
            reply = client.animate_image(path, prompt, **params)
            return str(client.fetch(reply["url"]))
        except Exception as exc:
            raise gr.Error(f"animation failed: {_daemon_error(exc)}") from exc

    def reuse_last(last: Any) -> Any:
        return last

    def generate_media(
        prompt: str,
        model: str | None,
        kind: str,
        steps: float,
        negative: str,
        seed: float | None,
    ) -> tuple[Any, Any]:
        if not prompt.strip():
            return None, None
        params: dict[str, Any] = {}
        if negative.strip():
            params["negative_prompt"] = negative
        if seed is not None:
            params["seed"] = int(seed)
        try:
            if kind == "video":
                reply = client.media_video(prompt, steps=int(steps), model=model or None, **params)
            else:
                reply = client.media_image(prompt, steps=int(steps), model=model or None, **params)
            path = str(client.fetch(reply["url"]))
        except Exception as exc:
            raise gr.Error(f"media generation failed: {_daemon_error(exc)}") from exc
        return (path, None) if kind == "image" else (None, path)

    with gr.Blocks(title="xnch LLM Stack") as demo:
        gr.Markdown("# xnch LLM Stack")
        with gr.Tab("Chat"):
            chatbot = gr.Chatbot()
            message = gr.Textbox(label="Message")
            with gr.Row():
                web_access = gr.Checkbox(label="Web access", value=False)
                send = gr.Button("Send", variant="primary")
            send.click(send_chat, [message, chatbot, web_access], [chatbot, message])
        with gr.Tab("Security"):
            sec_query = gr.Textbox(label="Security question", lines=3)
            sec_code = gr.File(label="Optional code file", type="filepath")
            sec_auto = gr.Checkbox(label="Auto-load the security model", value=False)
            sec_btn = gr.Button("Analyze", variant="primary")
            sec_out = gr.Markdown(label="Answer")
            sec_btn.click(security_query, [sec_query, sec_code, sec_auto], [sec_out])
        with gr.Tab("Media Gen"):
            media_prompt = gr.Textbox(label="Prompt")
            with gr.Row():
                media_model = gr.Dropdown(
                    choices=_media_choices(client), label="Model", allow_custom_value=True
                )
                media_kind = gr.Radio(["image", "video"], value="image", label="Type")
                media_steps = gr.Slider(1, 50, value=4, step=1, label="Steps")
            with gr.Row():
                media_negative = gr.Textbox(label="Negative prompt", placeholder="blurry, deformed")
                media_seed = gr.Number(label="Seed", precision=0)
            with gr.Row():
                enhance_btn = gr.Button("Enhance prompt")
                media_btn = gr.Button("Generate", variant="primary")
            enhance_btn.click(
                enhance,
                [media_prompt, media_seed],
                [media_prompt, media_negative, media_seed],
            )
            with gr.Row():
                media_img_out = gr.Image(label="Image", type="filepath")
                media_vid_out = gr.Video(label="Video")
            media_btn.click(
                generate_media,
                [media_prompt, media_model, media_kind, media_steps, media_negative, media_seed],
                [media_img_out, media_vid_out],
            )
            gr.Markdown("## Edit / animate an image")
            with gr.Row():
                media_edit_in = gr.Image(label="Input image", type="filepath", sources=["upload"])
                with gr.Column():
                    media_edit_prompt = gr.Textbox(label="Edit prompt", lines=2)
                    media_strength = gr.Slider(0.1, 1.0, value=0.6, step=0.05, label="Strength")
                    with gr.Row():
                        reuse_btn = gr.Button("Use last result")
                        edit_btn = gr.Button("Edit image", variant="primary")
                        anim_btn = gr.Button("Animate")
            reuse_btn.click(reuse_last, [media_img_out], [media_edit_in])
            edit_btn.click(
                edit_media,
                [media_edit_in, media_edit_prompt, media_strength, media_seed],
                [media_img_out],
            )
            anim_btn.click(
                animate_media,
                [media_edit_in, media_edit_prompt, media_steps, media_seed],
                [media_vid_out],
            )
        with gr.Tab("Audio"):
            with gr.Row():
                with gr.Column():
                    mic = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speech")
                    stt_btn = gr.Button("Transcribe")
                    transcript = gr.Textbox(label="Transcript")
                with gr.Column():
                    tts_text = gr.Textbox(label="Text to speak", lines=4)
                    tts_voice = gr.Dropdown(
                        ["af_heart", "af_bella", "am_michael", "bf_emma"],
                        value="af_heart",
                        label="Voice",
                    )
                    tts_speed = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Speed")
                    tts_btn = gr.Button("Speak", variant="primary")
                    tts_out = gr.Audio(label="Playback", type="filepath")
            stt_btn.click(transcribe, [mic], [transcript])
            tts_btn.click(speak, [tts_text, tts_voice, tts_speed], [tts_out])
        with gr.Tab("WebUI Dev"):
            web_prompt = gr.Textbox(label="Describe the UI", lines=3)
            with gr.Row():
                web_framework = gr.Dropdown(
                    ["html", "react", "vue", "svelte"], value="html", label="Framework"
                )
                web_component = gr.Textbox(label="Component", value="page")
            web_auto = gr.Checkbox(label="Auto-load the coder model", value=False)
            web_btn = gr.Button("Generate", variant="primary")
            web_out = gr.Code(label="Generated code", language="html")
            web_btn.click(
                webui_generate,
                [web_prompt, web_framework, web_component, web_auto],
                [web_out],
            )
        with gr.Tab("Settings"):
            gr.Dataframe(
                headers=["id", "name", "users", "#models"], value=stacks_df, interactive=False
            )
            stack_id = gr.Number(label="Stack id", value=1, precision=0)
            with gr.Row():
                activate_btn = gr.Button("Activate", variant="primary")
                deactivate_btn = gr.Button("Deactivate")
            model_name = gr.Textbox(label="Model name")
            with gr.Row():
                load_btn = gr.Button("Load model")
                unload_btn = gr.Button("Unload model")
            status_box = gr.Code(label="Daemon status", language="json", value="{}")
            activate_btn.click(activate, [stack_id], [status_box])
            deactivate_btn.click(deactivate, None, [status_box])
            load_btn.click(load_model, [model_name], [status_box])
            unload_btn.click(unload_model, [model_name], [status_box])
            refresh = gr.Button("Refresh status")
            refresh.click(refresh_status, None, [status_box])
    return cast(gr.Blocks, demo)


def main(daemon_url: str) -> None:
    from ..clients.rest import RestClient

    build_ui(RestClient(daemon_url)).launch(server_name="127.0.0.1", server_port=7860, share=False)
