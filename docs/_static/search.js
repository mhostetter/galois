// Search results are added in batches as the user types and scrolls.
(() => {
  const list = document.querySelector(".md-search-result__list");
  if (!list) return;

  const kinds = new Map();
  for (const icon of document.querySelectorAll(".md-sidebar--primary .objinfo-icon")) {
    const link = icon.closest("a");
    if (link) kinds.set(link.href, icon.title);
  }

  function decorate(item) {
    const label = item.querySelector(".search-result-objlabel");
    const icon = item.querySelector(".md-search-result__icon");
    if (!label || !icon) return;

    const link = label.closest("a");
    const type = kinds.get(link.href.replace(/#$/, "")) || label.textContent;
    label.textContent = type.replace(/^Python /, "").replace(/^data$/, "type alias");
    icon.dataset.kind = type;
    icon.setAttribute("aria-hidden", "true");
  }

  const observer = new MutationObserver(records => {
    for (const record of records) {
      for (const item of record.addedNodes) {
        if (item.nodeType === Node.ELEMENT_NODE) decorate(item);
      }
    }
  });
  observer.observe(list, { childList: true });
  for (const item of list.children) decorate(item);
})();
