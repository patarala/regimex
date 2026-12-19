"use strict";

function requestPlotLibrary(integrity) {
  if (parent === window || !/^https?:$/.test(location.protocol)) return null;
  return new Promise(resolve => {
    const {port1, port2} = new MessageChannel();
    function finish(blob) {
      clearTimeout(timer);
      port1.close();
      resolve(blob);
    }
    // A previous workspace version may not answer. Allow more time only
    // after the workspace has acknowledged the request and started a fetch.
    let timer = setTimeout(finish, 500);
    port1.onmessage = ({data}) => {
      if (data === "loading") {
        clearTimeout(timer);
        timer = setTimeout(finish, 20000);
      } else {
        finish(data instanceof Blob ? data : null);
      }
    };
    parent.postMessage({type: "regimex-plotly", integrity}, location.origin, [port2]);
  });
}

async function loadPreviewPlots() {
  const source = document.getElementById("plotly-runtime")?.content?.querySelector("script");
  if (!source) return;
  function load(url) {
    return new Promise(resolve => {
      const script = document.createElement("script");
      script.integrity = source.integrity;
      script.crossOrigin = "anonymous";
      script.onload = () => resolve(true);
      script.onerror = () => resolve(false);
      script.src = url;
      document.head.append(script);
    });
  }
  try {
    const blob = await requestPlotLibrary(source.integrity);
    if (blob) {
      const url = URL.createObjectURL(blob);
      try {
        if (await load(url)) return;
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  } catch {
    // Direct previews also work without a workspace or a message channel.
  }
  await load(source.getAttribute("src"));
}
