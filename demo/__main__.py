"""Launch the local PNGAN image demo with `python -m demo`."""

import json
import logging
from pathlib import Path
from time import perf_counter

import gradio as gr
import torch
from PIL import Image

from .prediction import DENOISERS, DEVICE, PROFILES, denoise, generate_noise


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets"
EXAMPLES = ROOT / "examples"
GENERATION = "Noise Generation"
REMOVAL = "Noise Removal"
CLEAN_EXAMPLES = [
    str(DATA / "SIDD/groundtruth/0010-0022.png"),
    str(EXAMPLES / "clean-scene.png"),
    str(EXAMPLES / "clean-building.png"),
]
REMOVAL_EXAMPLES = [
    (str(DATA / "SIDD/input/0010-0013.png"), "mirnet-sidd"),
    (str(DATA / "PolyU/input/NikonD800_5_125_6400_stair_11_real.png"), "mirnet-polyu"),
    (str(DATA / "Nam/input/1024_2560.png"), "ridnet-nam"),
]
APP_JS = (ROOT / "layout.js").read_text().replace(
    "__BENCHMARKS__", json.dumps([benchmark for _, benchmark in DENOISERS.values()])
)


def mode_defaults(mode):
    if mode == GENERATION:
        return CLEAN_EXAMPLES, "Clean image", "Clean / Noisy", "print-noisy.png", "PNGAN · Seed 0"
    return ([path for path, _ in REMOVAL_EXAMPLES], "Noisy image", "Input / Denoised",
            "sidd-restored.png", DENOISERS[REMOVAL_EXAMPLES[0][1]][0])


def select_mode(mode):
    paths, image_label, pair_label, result_file, caption = mode_defaults(mode)
    return (
        gr.update(visible=mode == GENERATION), gr.update(visible=mode == REMOVAL),
        gr.update(value=paths[0], label=image_label), gr.update(value=paths, selected_index=None),
        gr.update(value=(paths[0], str(EXAMPLES / result_file)), label=pair_label),
        f"{caption} · Example result", "auto", 0, REMOVAL_EXAMPLES[0][1],
    )


def select_example(mode, event: gr.SelectData):
    if mode == GENERATION:
        return CLEAN_EXAMPLES[event.index], gr.skip(), None, ""
    path, key = REMOVAL_EXAMPLES[event.index]
    return path, key, None, ""


def run_preview(path, predict, caption, *settings):
    if not path:
        raise gr.Error("Upload an image or choose an example.")
    started = perf_counter()
    try:
        with Image.open(path) as image:
            before, after = predict(image, *settings)
            resized = before.width * before.height < image.width * image.height
    except (OSError, RuntimeError, ValueError) as exc:
        logging.exception("PNGAN inference failed")
        raise gr.Error(str(exc)) from exc
    size = f"{after.width} × {after.height} px"
    if resized:
        size = f"Resized to {size}"
    return (before, after), f"{caption} · {size} · {perf_counter() - started:.1f} s"


def generate(path, profile, seed, progress=gr.Progress()):
    if profile not in PROFILES or seed is None or not 0 <= seed <= 2147483647 or int(seed) != seed:
        raise gr.Error("Choose a camera profile and an integer seed between 0 and 2147483647.")
    progress(0, desc="Generating camera noise")
    label = "Auto" if profile == "auto" else profile
    return run_preview(path, generate_noise, f"PNGAN · {label} · Seed {int(seed)}", profile, int(seed))


def restore(path, model_key, progress=gr.Progress()):
    if model_key not in DENOISERS:
        raise gr.Error("Choose a denoising model.")
    label, benchmark = DENOISERS[model_key]
    progress(0, desc=f"Running {label}")
    return run_preview(path, denoise, f"{label} · {benchmark}", model_key)


theme = gr.themes.Base(
    primary_hue="indigo", neutral_hue="slate", font=("Inter", "system-ui", "sans-serif")
).set(
    body_background_fill="#f5f7fb",
    border_color_primary="#d8e0ef",
    body_text_color_subdued="*neutral_700",
    body_text_color_subdued_dark="*neutral_300",
    link_text_color="#3555a1",
    link_text_color_dark="#a5b7ff",
    border_color_primary_dark="*neutral_700",
    button_primary_background_fill="#3659a1",
    button_primary_background_fill_hover="#294783",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
    button_primary_background_fill_dark="#425fa6",
    block_shadow="none",
    layout_gap="10px",
)

with gr.Blocks(
    theme=theme, css=(ROOT / "style.css").read_text(), js=APP_JS,
    head="<style>gradio-app footer { display: none !important; }</style>",
    title="PNGAN", analytics_enabled=False,
) as demo:
    with gr.Row(elem_id="space-header"):
        gr.HTML("<h1>PNGAN · NeurIPS 2021</h1>", elem_id="space-title")
    with gr.Row(elem_id="mode-row"):
        mode = gr.Radio([GENERATION, REMOVAL], value=GENERATION, label="Select a mode",
                        elem_id="mode-selector", container=True)
    with gr.Row(elem_classes="workspace"):
        with gr.Column(elem_id="input-pane", min_width=0):
            image = gr.Image(
                value=CLEAN_EXAMPLES[0], label="Clean image", type="filepath", image_mode=None, format="png", min_width=0,
                sources=["upload", "clipboard"], show_download_button=False, elem_id="noisy-image",
            )
            with gr.Column(min_width=0) as generation_controls:
                with gr.Row(elem_classes="generation-controls"):
                    profile = gr.Dropdown(
                        choices=[("Auto" if p == "auto" else p, p) for p in PROFILES],
                        value="auto", label="Camera profile", min_width=0, filterable=False, elem_id="camera-profile",
                    )
                    seed = gr.Number(value=0, label="Seed", precision=0, minimum=0, maximum=2147483647,
                                     min_width=0, elem_id="noise-seed")
                    synthesize = gr.Button("Generate noise", variant="primary", size="md", min_width=0, elem_id="generate-run")
            with gr.Column(visible=False, min_width=0) as removal_controls:
                with gr.Row(elem_classes="denoise-controls"):
                    gr.HTML('<span>Weights</span>', elem_classes="weights-caption")
                    model = gr.Dropdown(
                        choices=[(label, key) for key, (label, _) in DENOISERS.items()],
                        value=REMOVAL_EXAMPLES[0][1], label="Weights", show_label=False, container=False,
                        filterable=False, min_width=0, elem_id="denoise-weights",
                    )
                    run = gr.Button("Denoise", variant="primary", size="md", min_width=0, elem_id="denoise-run")
            status = gr.Markdown("PNGAN · Seed 0 · Example result", elem_classes="result-status")
            examples = gr.Gallery(
                CLEAN_EXAMPLES, label="Examples", min_width=0, columns=3, height="auto", object_fit="contain",
                interactive=False, allow_preview=False, show_download_button=False, show_fullscreen_button=False,
                elem_id="denoise-examples",
            )
        with gr.Column(elem_id="output-pane", min_width=0):
            comparison = gr.ImageSlider(
                value=(CLEAN_EXAMPLES[0], str(EXAMPLES / "print-noisy.png")),
                label="Clean / Noisy", type="pil", format="png", max_height=4096, min_width=0,
                interactive=False, show_download_button=True, elem_id="denoised-comparison",
            )

    examples.select(select_example, inputs=mode, outputs=[image, model, comparison, status], queue=False, api_name=False)
    denoised = run.click(restore, inputs=[image, model], outputs=[comparison, status],
                         api_name="denoise", concurrency_id="inference", concurrency_limit=1)
    generated = synthesize.click(generate, inputs=[image, profile, seed], outputs=[comparison, status],
                                 api_name="generate_noise", concurrency_id="inference", concurrency_limit=1)
    mode.change(select_mode, inputs=mode, outputs=[generation_controls, removal_controls, image, examples,
                comparison, status, profile, seed, model], cancels=[denoised, generated],
                queue=False, show_progress="hidden", api_name=False)
    image.input(lambda: (None, ""), outputs=[comparison, status], queue=False, api_name=False)


if __name__ == "__main__":
    if DEVICE.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name="127.0.0.1", share=False, max_file_size="15mb", ssr_mode=False,
    )
