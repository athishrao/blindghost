// Highlight placeholders and raw secrets using text nodes only (never innerHTML on raw text).
const TOKENS = {
  scrubbed: /(?<phi>__PHI_[a-f0-9]{6}__)|(?<key>\b(?:DB_PASSWORD|API_KEY|REDIS_URL|sk-ant)\b)/g,
  raw: /(?<secret>sk-ant-[A-Za-z0-9_-]+|correct horse battery|redis_pass_99|123-45-6789)/g
};

const paint = (el, text, lang) => {
  const out = document.createDocumentFragment();
  let last = 0;
  for (const m of TOKENS[lang] ? text.matchAll(TOKENS[lang]) : []) {
    const span = document.createElement("span");
    span.className = "tok-" + Object.keys(m.groups).find(k => m.groups[k] !== undefined);
    span.textContent = m[0];
    out.append(text.slice(last, m.index), span);
    last = m.index + m[0].length;
  }
  out.append(text.slice(last));
  const code = document.createElement("code");
  code.append(out);
  el.replaceChildren(code);
};

document.querySelectorAll("pre[data-lang]").forEach(el => paint(el, el.textContent, el.dataset.lang));

// Drag-to-compare slider (same pattern as boxcutter-core/site)
const stage = document.querySelector(".stage");
const slider = document.getElementById("slider");
if (stage && slider) {
  const show = x => {
    stage.style.setProperty("--x", x + "%");
    slider.value = x;
  };
  let auto = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const reach = () => {
    const widest = Math.max(...[...stage.querySelectorAll("code")].map(c => c.offsetWidth));
    return Math.min(96, 100 * (widest + 40) / stage.clientWidth);
  };
  show(reach() / 2);
  const tick = t => {
    if (!auto) return;
    const half = reach() / 2;
    show(half + (half - 2) * Math.sin(t / 1700));
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  slider.addEventListener("input", () => {
    auto = false;
    show(slider.value);
  });
}

// Copy buttons
document.querySelectorAll("[data-copy]").forEach(btn => {
  btn.addEventListener("click", async () => {
    const target = document.getElementById(btn.getAttribute("data-copy"));
    if (!target) return;
    try {
      await navigator.clipboard.writeText(target.textContent);
      const prev = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = prev; }, 1400);
    } catch {
      btn.textContent = "Select & copy";
    }
  });
});

// Modal dialogs (native <dialog>: Esc closes automatically)
document.querySelectorAll("[data-open-dialog]").forEach(trigger => {
  trigger.addEventListener("click", e => {
    const dialog = document.getElementById(trigger.getAttribute("data-open-dialog"));
    if (dialog && typeof dialog.showModal === "function") {
      e.preventDefault();
      dialog.showModal();
    }
  });
});
document.querySelectorAll("dialog.modal").forEach(dialog => {
  dialog.querySelectorAll("[data-close-dialog]").forEach(btn => {
    btn.addEventListener("click", () => dialog.close());
  });
  dialog.addEventListener("click", e => {
    if (e.target === dialog) dialog.close();
  });
});
if (location.hash === "#install-dialog") {
  const dialog = document.getElementById("install-dialog");
  if (dialog && typeof dialog.showModal === "function") dialog.showModal();
}
