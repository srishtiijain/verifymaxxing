/* Lightweight offline Chart.js 4-compatible UMD canvas renderer (zero CDN dependencies).
 * Supports line datasets, point styling, custom beforeDatasetsDraw plugins, and chart.update().
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.Chart = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  function Chart(ctx, config) {
    var target = typeof ctx === "string" ? document.getElementById(ctx) : ctx;
    this.ctx = target && target.getContext ? target.getContext("2d") : target;
    if (!this.ctx) {
      throw new Error("Chart: invalid canvas or 2D context");
    }
    this.canvas = this.ctx.canvas;
    this.config = config || {};
    this.data = this.config.data || { labels: [], datasets: [] };
    this.options = this.config.options || {};
    this.plugins = this.config.plugins || [];
    this.chartArea = { left: 42, top: 12, right: 300, bottom: 160 };
    this.scales = { x: null, y: null };

    var self = this;
    if (typeof ResizeObserver !== "undefined" && this.canvas.parentElement) {
      this._ro = new ResizeObserver(function () {
        self.update();
      });
      this._ro.observe(this.canvas.parentElement);
    }
    this.update();
  }

  Chart.prototype.destroy = function () {
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    if (this.ctx && this.canvas) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  };

  Chart.prototype.update = function () {
    var canvas = this.canvas;
    var ctx = this.ctx;
    if (!canvas || !ctx) return;

    var dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    var parent = canvas.parentElement;
    var rect = canvas.getBoundingClientRect();
    var pRect = parent ? parent.getBoundingClientRect() : null;
    var cssW = Math.max(240, Math.floor(rect.width || (pRect && pRect.width) || canvas.clientWidth || 560));
    var cssH = Math.max(140, Math.floor(rect.height || (pRect && pRect.height) || canvas.clientHeight || 190));

    if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
    }

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    var pad = { left: 42, right: 14, top: 12, bottom: 24 };
    var area = {
      left: pad.left,
      top: pad.top,
      right: cssW - pad.right,
      bottom: cssH - pad.bottom,
      width: Math.max(40, cssW - pad.left - pad.right),
      height: Math.max(40, cssH - pad.top - pad.bottom),
    };
    this.chartArea = area;

    var labels = this.data.labels || [];
    var n = Math.max(labels.length, 2);
    var yMin = 0;
    var yMax = 1;
    if (this.options.scales && this.options.scales.y) {
      if (typeof this.options.scales.y.min === "number") yMin = this.options.scales.y.min;
      if (typeof this.options.scales.y.max === "number") yMax = this.options.scales.y.max;
    }

    function xForIndex(i) {
      if (labels.length <= 1) return area.left;
      return area.left + (i / (n - 1)) * area.width;
    }
    function yForValue(v) {
      var clamped = Math.max(yMin, Math.min(yMax, v));
      var frac = (clamped - yMin) / (yMax - yMin || 1);
      return area.bottom - frac * area.height;
    }

    this.scales = {
      x: { getPixelForValue: xForIndex },
      y: { getPixelForValue: yForValue },
    };

    // Subtle hairline grid lines
    ctx.strokeStyle = "#232220";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#a8a49d";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (var g = 0; g <= 4; g++) {
      var val = yMin + (g / 4) * (yMax - yMin);
      var gy = Math.round(yForValue(val)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(area.left, gy);
      ctx.lineTo(area.right, gy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(val.toFixed(2), area.left - 7, gy);
    }

    // X axis labels
    var step = Math.max(1, Math.ceil(n / 10));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (var xi = 0; xi < labels.length; xi += step) {
      var xx = xForIndex(xi);
      ctx.fillText("t" + String(labels[xi]), xx, area.bottom + 6);
    }

    // Plugins: beforeDatasetsDraw
    for (var p = 0; p < this.plugins.length; p++) {
      if (typeof this.plugins[p].beforeDatasetsDraw === "function") {
        this.plugins[p].beforeDatasetsDraw(this);
      }
    }

    // Datasets
    var datasets = this.data.datasets || [];
    for (var d = 0; d < datasets.length; d++) {
      var ds = datasets[d];
      var vals = ds.data || [];
      if (!vals.length) continue;

      ctx.save();
      ctx.strokeStyle = ds.borderColor || "#e8805f";
      ctx.lineWidth = ds.borderWidth || 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      var started = false;
      for (var i = 0; i < vals.length; i++) {
        if (vals[i] === null || vals[i] === undefined) {
          started = false;
          continue;
        }
        var px = xForIndex(i);
        var py = yForValue(vals[i]);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();

      // Points
      for (var j = 0; j < vals.length; j++) {
        if (vals[j] === null || vals[j] === undefined) continue;
        var pr = Array.isArray(ds.pointRadius) ? ds.pointRadius[j] : (ds.pointRadius || 0);
        if (pr > 0) {
          var pbg = Array.isArray(ds.pointBackgroundColor)
            ? ds.pointBackgroundColor[j]
            : (ds.pointBackgroundColor || ds.borderColor || "#e8805f");
          ctx.fillStyle = pbg;
          ctx.beginPath();
          ctx.arc(xForIndex(j), yForValue(vals[j]), pr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }

    ctx.restore();
  };

  return Chart;
});
