"use strict";

(() => {
  const toggle = document.getElementById("teamToggle");
  const panel = document.getElementById("agentTeam");
  const close = document.getElementById("teamClose");
  const grid = document.getElementById("agentGrid");
  if (!toggle || !panel || !close || !grid) return;

  const components = [
    {
      name: "منظّم المهام",
      id: "MainAgent",
      kind: "المحرك الرئيسي",
      description: "يبني مخطط مهام مترابطًا ويفوّض الخطوات للوكلاء المتخصصين.",
      detail: "يحتاج خطة مهام صريحة؛ لا يحوّل رسائل الشات تلقائيًا إلى عمليات تنفيذ حاليًا.",
    },
    {
      name: "الباحث",
      id: "researcher",
      kind: "وكيل متخصص",
      description: "يبحث داخل النصوص التي تُمرّر له ضمن المهمة.",
      detail: "لا يتصفح الإنترنت ولا يجمع بيانات من أنظمة خارجية.",
    },
    {
      name: "الحاسبة",
      id: "calculator",
      kind: "وكيل متخصص",
      description: "ينفّذ عمليات حسابية عبر أداة مقيدة.",
      detail: "صلاحياته محصورة في الحساب؛ لا ينفّذ أوامر نظام.",
    },
  ];

  function renderComponents() {
    grid.replaceChildren(...components.map((component) => {
      const card = document.createElement("article");
      card.className = "agent-card";
      const top = document.createElement("div");
      top.className = "agent-card-top";
      const name = document.createElement("h3");
      name.textContent = component.name;
      const kind = document.createElement("span");
      kind.className = "agent-kind";
      kind.textContent = component.kind;
      const id = document.createElement("code");
      id.textContent = component.id;
      const description = document.createElement("p");
      description.textContent = component.description;
      const detail = document.createElement("p");
      detail.className = "agent-detail";
      detail.textContent = component.detail;
      top.append(name, kind);
      card.append(top, id, description, detail);
      return card;
    }));
  }

  function setOpen(open) {
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    if (open) panel.focus();
  }

  toggle.addEventListener("click", () => setOpen(panel.hidden));
  close.addEventListener("click", () => {
    setOpen(false);
    toggle.focus();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) {
      setOpen(false);
      toggle.focus();
    }
  });

  renderComponents();
})();
