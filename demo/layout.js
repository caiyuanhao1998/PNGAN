() => {
    const source = "#noisy-image .image-frame img";
    const root = document.documentElement;
    let pending;

    function fitWorkspace() {
        const height = window.innerHeight;
        root.style.setProperty("--space-height", height + "px");
        const row = document.querySelector(".workspace");
        if (!row) return;
        const shell = row.parentElement;
        const shortViewport = height <= 395 || (window.innerWidth >= 960 && height <= 600);
        shell.toggleAttribute("data-short-space", shortViewport);
        shell.toggleAttribute("data-inline-heading", !shortViewport && height <= 780);
        const image = row.querySelector("#noisy-image:not(.fullscreen) .upload-container");
        const output = row.querySelector("#denoised-comparison:not(.fullscreen) :is(.image-container, .empty)");
        if (!image || !output) return;
        const left = row.querySelector("#input-pane");
        const style = getComputedStyle(row);
        const gap = parseFloat(style.columnGap);
        const ratio = Number(style.getPropertyValue("--image-ratio")) || 1;
        const short = style.getPropertyValue("--side-controls").trim() === "1";
        const room = height - (row.getBoundingClientRect().top + window.scrollY)
            - parseFloat(style.paddingTop) - row.clientTop - 10;
        const input = row.querySelector("#noisy-image");
        const chrome = (short ? input : left).offsetHeight - image.offsetHeight;
        const ceiling = parseFloat(style.getPropertyValue("--preview-max"));
        const limit = Math.max(12, Math.min(ceiling, Math.floor(room - chrome)));
        row.style.setProperty("--preview-limit", limit + "px");
        if (short) return;

        // Fit both image columns at native aspect ratio, leaving room for the controls.
        const outputChrome = row.offsetHeight - output.clientHeight;
        const controlWidth = parseFloat(style.getPropertyValue("--controls-min"));
        const ideal = Math.max(controlWidth, limit * ratio + 2)
            + Math.max(128, (limit + chrome - outputChrome) * ratio + 2) + gap;
        shell.style.setProperty("--fit-width", Math.round(ideal) + "px");
        const width = row.clientWidth - gap;
        const min = Math.min(controlWidth, width * .54);
        const leftWidth = Math.max(min, Math.min(width / 2, (width - (chrome - outputChrome) * ratio) / 2));
        row.style.setProperty("--input-track", Math.round(leftWidth) + "px");
    }
    function schedule() {
        cancelAnimationFrame(pending);
        pending = requestAnimationFrame(fitWorkspace);
    }
    const observer = new ResizeObserver(schedule);
    function bind(image) {
        if (!image.matches(source) || !image.naturalWidth || !image.naturalHeight) return;
        const row = image.closest(".workspace");
        row.closest(".gradio-container").style.setProperty("--image-ratio", image.naturalWidth / image.naturalHeight);
        observer.observe(row);
        observer.observe(row.querySelector("#input-pane"));
        observer.observe(row.parentElement.querySelector("#space-header"));
        observer.observe(row.parentElement.querySelector("#mode-row"));
        schedule();
    }
    document.addEventListener("load", event => {
        if (event.target instanceof HTMLImageElement) bind(event.target);
    }, true);
    document.querySelectorAll(source).forEach(bind);
    window.addEventListener("resize", schedule);
    schedule();

    const benchmarks = __BENCHMARKS__;
    document.addEventListener("focusin", function initWeights(event) {
        const weights = event.target.closest("#denoise-weights");
        if (!weights) return;
        function describeOptions() {
            for (const option of weights.querySelectorAll('[role="option"]')) {
                option.setAttribute("aria-description", benchmarks[option.dataset.index]);
            }
        }
        new MutationObserver(describeOptions).observe(weights, {childList: true, subtree: true});
        describeOptions();
        document.removeEventListener("focusin", initWeights);
    });
}
