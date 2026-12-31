// Sphinx Immaterial reads data-copy when its copy button is clicked.
for (const code of document.querySelectorAll(".highlight pre > code")) {
  const prompts = code.querySelectorAll(".gp");
  if (!prompts.length) continue;

  // Each prompt marks one input line. Stop at the newline before any output.
  const lines = Array.from(prompts, prompt => {
    let line = "";
    for (let node = prompt.nextSibling; node; node = node.nextSibling) {
      const text = node.textContent;
      const end = text.indexOf("\n");
      if (end !== -1) return line + text.slice(0, end);
      line += text;
    }
    return line;
  });
  code.dataset.copy = lines.join("\n").trimEnd();
}
