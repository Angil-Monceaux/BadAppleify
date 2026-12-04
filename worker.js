const params = new URLSearchParams(self.location.search)
const scriptName = params.get("script") || "./badappleify.js"

try {
  const badAppleifyModule = await import(scriptName)
  const wasmName = scriptName.replace(".js", "_bg.wasm")

  await badAppleifyModule.default(wasmName)
} catch (e) {
  console.error("worker failed to initialize:", e)
  throw e
}
