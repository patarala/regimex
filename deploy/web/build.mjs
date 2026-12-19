import {mkdir, writeFile} from "node:fs/promises";
import {join, resolve} from "node:path";
import {rollup} from "@rollup/wasm-node";

const [source, destination] = process.argv.slice(2);
if (!source || !destination) throw new Error("Usage: node build.mjs WEB_SOURCE OUTPUT_DIRECTORY");

// Each section can load from another replica during a rolling update. Keep its
// public entry point and the shared tooltip state in ui.js at stable URLs.
const sections = ["analysis-workspace.js", "training.js", "integrations.js"];
const external = ["./ui.js", ...sections.map(name => "./" + name)];
await mkdir(destination, {recursive: true});
for (const name of ["app.js", ...sections]) {
  const bundle = await rollup({
    input: resolve(source, name),
    external,
    onwarn(warning) { throw new Error(warning.message); },
  });
  try {
    const {output} = await bundle.generate({format: "es"});
    if (output.length !== 1 || output[0].type !== "chunk") {
      throw new Error(`Unexpected chunks for ${name}. Register lazy sections in build.mjs.`);
    }
    await writeFile(join(destination, name), output[0].code, {flag: "wx"});
  } finally {
    await bundle.close();
  }
}
