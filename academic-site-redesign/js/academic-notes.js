(() => {
  const filter = document.getElementById("topic-filter");
  const select = document.getElementById("topic-select");
  const count = document.getElementById("topic-count");
  const empty = document.getElementById("no-matching-notes");
  const notes = Array.from(document.querySelectorAll("[data-post]"), element => ({
    element,
    topics: Array.from(element.querySelectorAll("[data-topic]"), tag => tag.dataset.topic),
  }));

  function update() {
    let visible = 0;
    for (const { element, topics } of notes) {
      element.hidden = Boolean(select.value) && !topics.includes(select.value);
      if (!element.hidden) visible++;
    }
    count.textContent = visible === 1 ? "1 note" : visible + " notes";
    empty.hidden = visible !== 0;
  }

  const requested = new URLSearchParams(window.location.search).get("topic");
  if (Array.from(select.options).some(option => option.value === requested)) {
    select.value = requested;
  }
  select.addEventListener("change", update);
  filter.hidden = false;
  update();
})();