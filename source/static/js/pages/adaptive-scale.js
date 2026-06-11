(function () {
  function initAdaptiveScale(config) {
    const options = config || {};
    const baseFont = options.baseFont || 16;
    const minScale = options.minScale || 0.95;
    const maxScale = options.maxScale || 1.18;
    const refW = options.refW || 1920;
    const refH = options.refH || 1080;

    function applyAdaptiveScale() {
      const w = Math.max(window.innerWidth || 0, 320);
      const h = Math.max(window.innerHeight || 0, 480);
      const scale = Math.min(maxScale, Math.max(minScale, Math.min(w / refW, h / refH)));
      document.documentElement.style.fontSize = (baseFont * scale).toFixed(2) + "px";
    }

    window.addEventListener("resize", applyAdaptiveScale, { passive: true });
    applyAdaptiveScale();
  }

  window.initAdaptiveScale = initAdaptiveScale;
})();
