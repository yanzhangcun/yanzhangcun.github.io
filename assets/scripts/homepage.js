(() => {
  const nav = document.querySelector(".sidebar");
  const button = nav.querySelector("button");
  const menu = document.getElementById("links");
  const small = matchMedia("(max-width: 880px)");
  const links = Array.from(menu.querySelectorAll('a[href^="#"]'));
  const sections = links.map(link => document.querySelector(link.hash));

  function showMenu(open) {
    menu.hidden = small.matches && !open;
    button.setAttribute("aria-expanded", String(!menu.hidden));
  }

  button.hidden = false;
  nav.classList.add("ready");
  showMenu(false);
  small.addEventListener("change", () => showMenu(false));
  button.addEventListener("click", () => showMenu(menu.hidden));
  nav.addEventListener("click", event => {
    if (event.target.closest("a")) showMenu(false);
  });
  document.addEventListener("click", event => {
    if (small.matches && !nav.contains(event.target)) showMenu(false);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && small.matches && !menu.hidden) {
      showMenu(false);
      button.focus();
    }
  });

  // The last section can be shorter than the viewport.
  let current;
  function markSection() {
    const atEnd = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    const threshold = small.matches ? 84 : 45;
    const requested = sections.findIndex(section => "#" + section.id === location.hash);
    const atTarget = atEnd && requested >= 0 && sections[requested].getBoundingClientRect().top >= 0;
    const index = atTarget ? requested : atEnd ? sections.length - 1 :
      Math.max(0, sections.filter(section => section.getBoundingClientRect().top <= threshold).length - 1);
    if (current === links[index]) return;
    current?.removeAttribute("aria-current");
    current = links[index];
    current.setAttribute("aria-current", "location");
  }
  window.addEventListener("scroll", markSection, { passive: true });
  window.addEventListener("resize", markSection);

  // Keep the 640 px table usable without scripts and in the RSS feed.
  const grids = document.getElementById("yolo-grids");
  if (grids) {
    const table = grids.querySelector("table");
    const size = table.caption.querySelector("span");
    const total = table.tFoot.querySelector("td");
    const control = document.createElement("label");
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min: "320", max: "1280", step: "32", value: "640" });
    const reset = document.createElement("button");
    reset.type = "button";
    reset.textContent = "恢复 640";
    control.append("输入边长", input);
    const controls = document.createElement("div");
    controls.append(control, reset);
    grids.prepend(controls);

    function updateGrids() {
      size.textContent = input.value;
      let count = 0;
      for (const row of table.tBodies[0].rows) {
        const side = input.valueAsNumber / Number(row.cells[1].textContent);
        row.cells[2].textContent = side + " × " + side;
        row.cells[3].textContent = side * side;
        count += side * side;
      }
      total.textContent = count;
      input.setAttribute("aria-valuetext", input.value + " 像素，" + count + " 个候选位置");
    }
    input.addEventListener("input", updateGrids);
    reset.addEventListener("click", () => {
      input.value = "640";
      updateGrids();
    });
    updateGrids();
  }

  const notes = Array.from(document.querySelectorAll("#notes details"));
  const topic = document.getElementById("topic");
  const count = document.getElementById("count");
  const expand = document.getElementById("expand");
  const query = new URLSearchParams(location.search);
  const oldTag = query.get("topic");
  const legacy = oldTag && notes.some(note => note.dataset.tags.split("|").includes(oldTag));
  if (legacy) topic.add(new Option(oldTag, oldTag));
  if (Array.from(topic.options).some(option => option.value === oldTag)) topic.value = oldTag;

  function setLabel() {
    expand.textContent = notes.every(note => note.hidden || note.open) ? "Collapse all" : "Expand all";
  }
  function filter() {
    let visible = 0;
    for (const note of notes) {
      note.hidden = topic.value !== "" && note.dataset.topic !== topic.value &&
        !note.dataset.tags.split("|").includes(topic.value);
      if (!note.hidden) visible++;
    }
    count.textContent = visible + (visible === 1 ? " note" : " notes");
    setLabel();
    markSection();
  }
  function followBookmark() {
    const target = document.getElementById(location.hash.slice(1));
    const note = target?.closest("#notes details");
    if (note) {
      if (note.hidden) {
        topic.value = "";
        filter();
        if (location.protocol !== "file:") {
          const url = new URL(location.href);
          url.searchParams.delete("topic");
          history.replaceState(null, "", url);
        }
      }
      note.open = true;
      target.scrollIntoView();
    }
    markSection();
  }

  topic.addEventListener("change", () => {
    filter();
    if (location.protocol === "file:") return;
    const url = new URL(location.href);
    if (topic.value) url.searchParams.set("topic", topic.value);
    else url.searchParams.delete("topic");
    url.hash = "notes";
    history.replaceState(null, "", url);
  });
  notes.forEach(note => note.addEventListener("toggle", setLabel));
  expand.addEventListener("click", () => {
    const open = notes.some(note => !note.hidden && !note.open);
    for (const note of notes) if (!note.hidden) note.open = open;
    setLabel();
  });
  document.querySelector(".tools").hidden = false;
  filter();
  window.addEventListener("hashchange", followBookmark);
  followBookmark();
})();
