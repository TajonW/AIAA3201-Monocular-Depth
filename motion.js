
(() => {
  const motionAllowed = matchMedia("(prefers-reduced-motion: no-preference)");
  const page = document.documentElement;
  const masthead = document.querySelector(".masthead");
  const navigation = masthead.querySelector("nav");
  const pageSections = [
    { section: document.querySelector(".hero"), link: null },
    ...[...navigation.querySelectorAll('a[href^="#"]')].map(link => ({
      section: document.getElementById(link.hash.slice(1)),
      link,
    })),
  ];
  const canSpring = typeof Element.prototype.animate === "function";
  const speedWindow = 120;
  const recentScroll = [];
  const surfaces = [...document.querySelectorAll("[data-motion]")].map(element => ({
    element,
    layoutBox: element.classList.contains("motion-backdrop") ? element.parentElement : element,
    visible: false,
    spring: null,
  }));

  let previousY = window.scrollY;
  let previousTime = 0;
  let frame = 0;
  let floatOffset = 0;
  let mastheadHeight = 0;
  let navigationFrame = 0;
  let currentLink = null;

  function layoutTop(element) {
    // Use the layout position so a spring cannot change its own entry boundary.
    let top = element.offsetTop;
    for (let parent = element.offsetParent; parent; parent = parent.offsetParent) {
      top += parent.offsetTop + parent.clientTop;
    }
    return top;
  }

  function updateCurrentSection(y) {
    const viewportTop = y + mastheadHeight;
    const viewportBottom = y + window.innerHeight;
    let largestVisible = 0;
    let nextLink = null;

    if (y > 0) {
      for (const { section, link } of pageSections) {
        const top = layoutTop(section);
        const bottom = top + section.offsetHeight;
        const visible = Math.min(bottom, viewportBottom) - Math.max(top, viewportTop);
        if (visible > largestVisible) {
          largestVisible = visible;
          nextLink = link;
        }
      }
    }

    if (nextLink === currentLink) return;
    currentLink?.removeAttribute("aria-current");
    currentLink = nextLink;
    currentLink?.setAttribute("aria-current", "location");
  }

  function collectEntries(y) {
    const visibleTop = y + mastheadHeight;
    const bottom = y + window.innerHeight;
    const entries = [];
    for (const surface of surfaces) {
      const top = layoutTop(surface.layoutBox);
      const height = surface.layoutBox.offsetHeight;
      const visible = height > 0 && top < bottom && top + height > visibleTop;
      if (visible && !surface.visible) entries.push(surface);
      surface.visible = visible;
    }
    return entries;
  }

  function playSpring(surface, velocity) {
    const strength = Math.min(Math.abs(velocity) / 2.3, 1) ** 1.5;
    const direction = Math.sign(velocity);
    const start = direction * (4.5 + 23.5 * strength);
    const overshoot = -direction * (.9 + 8.1 * strength);
    const returnOffset = direction * (.25 + 3 * strength);
    surface.spring?.cancel();
    surface.spring = surface.element.animate([
      { transform: 'translateY(' + start + 'px)', offset: 0, easing: "cubic-bezier(.20, .68, .34, 1)" },
      { transform: 'translateY(' + overshoot + 'px)', offset: .52, easing: "ease-out" },
      { transform: 'translateY(' + returnOffset + 'px)', offset: .76, easing: "ease-in-out" },
      { transform: 'translateY(' + (-returnOffset * .18) + 'px)', offset: .91, easing: "ease-out" },
      { transform: "none", offset: 1 },
    ], { duration: 430 + 110 * strength });
  }

  function scrollVelocity(distance, time) {
    if (distance === 0) return 0;
    const direction = Math.sign(distance);
    while (recentScroll.length && recentScroll[0].time < time - speedWindow) recentScroll.shift();
    if (recentScroll.length && Math.sign(recentScroll[0].distance) !== direction) recentScroll.length = 0;
    recentScroll.push({ distance, time });
    return recentScroll.reduce((sum, sample) => sum + sample.distance, 0) / speedWindow;
  }

  function resetFloat() {
    page.style.removeProperty("--scroll-float");
    floatOffset = 0;
    previousTime = 0;
    frame = 0;
  }

  function updateMotion(time) {
    const y = window.scrollY;
    if (y !== previousY) updateCurrentSection(y);
    if (!motionAllowed.matches) {
      previousY = y;
      frame = 0;
      return;
    }

    const elapsed = previousTime ? Math.max(8, Math.min(42, time - previousTime)) : 16;
    const velocity = scrollVelocity(y - previousY, time);
    previousY = y;
    previousTime = time;

    if (velocity !== 0) {
      const entries = collectEntries(y);
      if (canSpring) for (const surface of entries) playSpring(surface, velocity);
    }

    const target = Math.max(-6, Math.min(6, velocity * 3.9));
    floatOffset += (target - floatOffset) * (1 - Math.exp(-elapsed / 48));
    if (target === 0 && Math.abs(floatOffset) < .04) {
      resetFloat();
      return;
    }

    page.style.setProperty("--scroll-float", "0 " + floatOffset.toFixed(2) + "px");
    frame = requestAnimationFrame(updateMotion);
  }

  function refreshLayout() {
    const height = masthead.offsetHeight;
    if (height !== mastheadHeight) {
      mastheadHeight = height;
      page.style.setProperty("--masthead-height", height + "px");
    }
    const y = window.scrollY;
    updateCurrentSection(y);
    if (y === previousY) collectEntries(y);
  }

  function stopNavigation() {
    cancelAnimationFrame(navigationFrame);
    navigationFrame = 0;
  }

  function glideTo(section) {
    stopNavigation();
    const start = window.scrollY;
    const padding = Number.parseFloat(getComputedStyle(page).scrollPaddingTop);
    const maxY = Math.max(0, document.body.offsetHeight - page.clientHeight);
    const end = Math.min(maxY, Math.max(0, layoutTop(section) - padding));
    const distance = end - start;
    if (Math.abs(distance) < 1) return;

    const duration = Math.min(420, 220 + Math.abs(distance) * .12);
    const startTime = performance.now();
    function step(time) {
      const progress = Math.max(0, Math.min(1, (time - startTime) / duration));
      const eased = progress * progress * (3 - 2 * progress);
      window.scrollTo({ top: start + distance * eased, behavior: "instant" });
      navigationFrame = progress < 1 ? requestAnimationFrame(step) : 0;
    }
    navigationFrame = requestAnimationFrame(step);
  }

  refreshLayout();
  if ("ResizeObserver" in window) {
    const layoutObserver = new ResizeObserver(refreshLayout);
    layoutObserver.observe(masthead);
    for (const { section } of pageSections) layoutObserver.observe(section);
  }
  window.addEventListener("resize", refreshLayout, { passive: true });
  document.addEventListener("toggle", refreshLayout, true);
  document.querySelector("#page-language").addEventListener("change", refreshLayout);
  navigation.addEventListener("click", event => {
    if (!motionAllowed.matches || event.defaultPrevented || event.button !== 0 ||
        event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    const section = document.getElementById(link.hash.slice(1));
    if (!section) return;

    if (window.location.hash !== link.hash) {
      window.history.pushState(null, "", link.hash);
    }
    event.preventDefault();
    section.focus({ preventScroll: true });
    glideTo(section);
  });
  window.addEventListener("wheel", stopNavigation, { passive: true });
  window.addEventListener("pointerdown", stopNavigation, { passive: true });
  window.addEventListener("popstate", stopNavigation);
  window.addEventListener("keydown", event => {
    const scrollKeys = ["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " ", "Escape"];
    if (navigationFrame && scrollKeys.includes(event.key)) stopNavigation();
  });
  window.addEventListener("scroll", () => {
    if (!frame) frame = requestAnimationFrame(updateMotion);
  }, { passive: true });

  motionAllowed.addEventListener("change", () => {
    stopNavigation();
    cancelAnimationFrame(frame);
    resetFloat();
    recentScroll.length = 0;
    for (const surface of surfaces) surface.spring?.cancel();
    previousY = window.scrollY;
    updateCurrentSection(previousY);
    collectEntries(previousY);
  });
})();

