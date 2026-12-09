const languageMenu = document.querySelector("#page-language");
const languageTrigger = languageMenu.querySelector("summary");
const currentLanguage = languageMenu.querySelector(".current-language");
const languageOptions = [...languageMenu.querySelectorAll("[data-language]")];
const translatedText = [...document.querySelectorAll("[data-zh]")].map(element => ({
  element,
  english: element.textContent,
  chinese: element.dataset.zh,
}));

const translatedAttributes = ["aria-label", "alt", "content"].flatMap(attribute =>
  [...document.querySelectorAll(`[data-zh-${attribute}]`)].map(element => ({
    element,
    attribute,
    english: element.getAttribute(attribute),
    chinese: element.getAttribute(`data-zh-${attribute}`),
  }))
);

function selectLanguage(option) {
  const language = option.dataset.language;
  const useChinese = language === "zh-CN";
  document.documentElement.lang = language;

  for (const { element, english, chinese } of translatedText) {
    element.textContent = useChinese ? chinese : english;
  }
  for (const { element, attribute, english, chinese } of translatedAttributes) {
    element.setAttribute(attribute, useChinese ? chinese : english);
  }

  currentLanguage.textContent = option.textContent;
  currentLanguage.lang = language;
  languageTrigger.setAttribute("aria-label", (useChinese ? "语言" : "Language") + " · " + option.textContent);
  for (const button of languageOptions) button.setAttribute("aria-pressed", String(button === option));
  languageMenu.open = false;
  languageTrigger.focus({ preventScroll: true });
  languageMenu.dispatchEvent(new Event("change"));
}

for (const option of languageOptions) {
  option.addEventListener("click", () => selectLanguage(option));
}

languageMenu.addEventListener("keydown", event => {
  if (!languageMenu.open) return;
  if (event.key === "Escape") {
    event.preventDefault();
    languageMenu.open = false;
    languageTrigger.focus({ preventScroll: true });
  } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const direction = event.key === "ArrowDown" ? 1 : -1;
    const focused = languageOptions.indexOf(document.activeElement);
    const next = focused === -1
      ? (direction > 0 ? 0 : languageOptions.length - 1)
      : (focused + direction + languageOptions.length) % languageOptions.length;
    languageOptions[next].focus({ preventScroll: true });
  }
});
languageMenu.addEventListener("focusout", event => {
  if (event.relatedTarget && !languageMenu.contains(event.relatedTarget)) languageMenu.open = false;
});
document.addEventListener("click", event => {
  if (languageMenu.open && !languageMenu.contains(event.target)) languageMenu.open = false;
});
languageMenu.hidden = false;
