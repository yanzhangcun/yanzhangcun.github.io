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
    if (notes.includes(target)) {
      if (target.hidden) {
        topic.value = "";
        filter();
      }
      target.open = true;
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
