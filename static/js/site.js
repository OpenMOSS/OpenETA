document.addEventListener("DOMContentLoaded", () => {
  const burger = document.querySelector(".navbar-burger");
  const menu = document.getElementById("main-nav");
  if (burger && menu) {
    burger.addEventListener("click", () => {
      const active = burger.classList.toggle("is-active");
      menu.classList.toggle("is-active", active);
      burger.setAttribute("aria-expanded", String(active));
    });
    menu.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => {
      burger.classList.remove("is-active");
      menu.classList.remove("is-active");
      burger.setAttribute("aria-expanded", "false");
    }));
  }

  // Copy BibTeX button
  document.querySelectorAll("[data-copy-target]").forEach((button) => {
    button.addEventListener("click", async () => {
      const target = document.getElementById(button.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText);
        const original = button.textContent;
        button.textContent = "Copied";
        window.setTimeout(() => { button.textContent = original; }, 1600);
      } catch (_) {
        button.textContent = "Select text to copy";
      }
    });
  });

  // Interactive Demo Gallery Category Filters
  const filterButtons = document.querySelectorAll("[data-demo-filter]");
  const demoItems = document.querySelectorAll("[data-demo-category]");
  if (filterButtons.length && demoItems.length) {
    filterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const filter = btn.dataset.demoFilter;
        filterButtons.forEach((b) => b.classList.toggle("is-active", b === btn));
        demoItems.forEach((item) => {
          const cats = (item.dataset.demoCategory || "").split(" ");
          const show = filter === "all" || cats.includes(filter);
          item.classList.toggle("is-hidden", !show);
        });
      });
    });
  }
});
