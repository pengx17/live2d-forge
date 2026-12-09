#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";

function usage() {
  console.log(`Optional auxiliary portrait & See-through guide generator (external to core live2d-forge CLI)

Usage:
  node tools/gen_guides.mjs --mode open-mouth --input <orig.png> -o <open_mouth.png> [--mood warm|stoic|cheerful] [--feedback <text>]
  node tools/gen_guides.mjs --mode back-hair --input <orig.png> --back-hair <raw_back_hair.png> -o <backhair_clean.png> [--feedback <text>]
  node tools/gen_guides.mjs --mode art --desc "<portrait description>" -o <portrait.png> [--ref <img...>]

Environment:
  GEMINI_API_KEY (uses gemini-3.1-flash-image-preview / GEMINI_IMAGE_MODEL)`);
}

const RIG_ART_RULES = [
  "Hands and anything they hold stay fully in front of the body and clear of the skirt or coat.",
  "Pendants, brooches and knots have clear gaps or a contrasting outline against the cloth or skin behind them.",
  "Hair strands do not lie over the arms or cross in front of shoulders and chest.",
  "Side locks beside the face have a clean outer outline with background right next to them.",
  "Arms are relaxed with a slight bend or hand on hip; not both arms hanging straight and stiff.",
  "No lace, mesh, sheer fabric, or fine chains crossing skin.",
  "Stylized 2D anime rendering; upper body or 3/4 portrait, eyes and closed mouth fully visible, clean solid white #FFFFFF background.",
].join("\n- ");

async function callGeminiImage(prompt, refPaths) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) throw new Error("GEMINI_API_KEY is required");
  const model = process.env.GEMINI_IMAGE_MODEL || "gemini-3.1-flash-image-preview";
  const parts = [{ text: prompt }];
  for (const p of refPaths) {
    const ext = path.extname(p).toLowerCase();
    const mime = ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ext === ".webp" ? "image/webp" : "image/png";
    parts.push({ inlineData: { mimeType: mime, data: fs.readFileSync(p).toString("base64") } });
  }
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [{ parts }],
      generationConfig: { responseModalities: ["IMAGE"], imageConfig: { aspectRatio: "1:1" } },
    }),
  });
  if (!resp.ok) throw new Error(`Gemini HTTP ${resp.status}: ${await resp.text()}`);
  const data = await resp.json();
  for (const cand of data.candidates || []) {
    for (const part of cand.content?.parts || []) {
      const b64 = part.inlineData?.data || part.inline_data?.data;
      if (b64) return Buffer.from(b64, "base64");
    }
  }
  throw new Error("Gemini returned no image payload");
}

async function main() {
  const args = process.argv.slice(2);
  if (!args.length || args.includes("-h") || args.includes("--help")) { usage(); process.exit(0); }
  let mode = "";
  let input = "";
  let backHair = "";
  let out = "";
  let desc = "";
  let mood = "warm";
  let feedback = "";
  const refs = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--mode" && args[i + 1]) mode = args[++i];
    else if ((a === "--input" || a === "-i") && args[i + 1]) input = args[++i];
    else if (a === "--back-hair" && args[i + 1]) backHair = args[++i];
    else if ((a === "-o" || a === "--out") && args[i + 1]) out = args[++i];
    else if (a === "--desc" && args[i + 1]) desc = args[++i];
    else if (a === "--mood" && args[i + 1]) mood = args[++i];
    else if (a === "--feedback" && args[i + 1]) feedback = args[++i];
    else if (a === "--ref" && args[i + 1]) refs.push(args[++i]);
  }
  if (!mode || !out) { usage(); process.exit(1); }
  const extra = feedback ? `\nFIX THESE DEFECTS: ${feedback}` : "";
  let prompt = "";
  let inputs = [];
  if (mode === "open-mouth") {
    if (!input) throw new Error("--input is required");
    prompt = `Edit the attached character portrait on a pure solid white #FFFFFF background. Keep everything 100% pixel-identical EXCEPT open the closed mouth into a clean natural speaking mouth (mood=${mood}) with exact closed-mouth corner width, thin upper-teeth edge, and warm natural interior matching the painting style.${extra}`;
    inputs = [input];
  } else if (mode === "back-hair") {
    if (!input || !backHair) throw new Error("--input and --back-hair are required");
    prompt = `Edit the first attached back-hair cutout using the second portrait ONLY as art-style reference, on a pure solid white #FFFFFF background. Paint ONLY the back hair with exact 1:1 outer silhouette, solid continuous strands behind face/neck/torso, ZERO face/neck/clothing/jewelry.${extra}`;
    inputs = [backHair, input];
  } else if (mode === "art") {
    if (!desc) throw new Error("--desc is required");
    prompt = `${desc}\n\nThis portrait will be split into layers and rigged as a Live2D model. Follow these constraints:\n- ${RIG_ART_RULES}${extra}`;
    inputs = refs;
  } else {
    throw new Error(`unknown --mode: ${mode}`);
  }
  const bytes = await callGeminiImage(prompt, inputs);
  fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
  fs.writeFileSync(out, bytes);
  console.log(`[gen-guides] saved ${out} (${(bytes.length / 1024).toFixed(1)} KB)`);
}

main().catch((err) => { console.error(err.message || err); process.exit(1); });
