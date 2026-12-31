// Keep all signatures visible when JavaScript is unavailable.
(() => {
  const signatures = document.querySelectorAll(".galois-api-heading + dl.objdesc > dt.sig");
  if (signatures.length < 2) return;

  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "galois-overloads";
  const count = signatures.length - 1;
  const label = count === 1 ? "1 more signature" : count + " more signatures";

  function setExpanded(expanded) {
    toggle.setAttribute("aria-expanded", String(expanded));
    toggle.textContent = expanded ? "Hide additional signatures" : "Show " + label;
  }

  setExpanded(false);
  toggle.addEventListener("click", () => setExpanded(toggle.getAttribute("aria-expanded") !== "true"));
  signatures[0].append(toggle);
})();
