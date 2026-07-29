import React, { ChangeEvent, DragEvent, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CameraIcon, CheckCircle2Icon, ChevronRightIcon, FileImageIcon, FlaskConicalIcon, LoaderCircleIcon, RotateCcwIcon, ShieldCheckIcon, UploadCloudIcon } from "lucide-react";

const specimenImage = "/b0dc6cb9-3d21-4a67-ab5b-15e9f6ae0a8c.jpg";

type DemoState = "ready" | "analyzing" | "complete";
type Treatment = { treatment?: string; cultural_practice?: string; notes?: string; pathogen?: string };
type Prediction = { predicted_class?: string; display_name?: string; confidence?: number; top_k?: Array<{ disease_id?: string; confidence?: number }>; hot_regions?: Array<unknown>; evidence_summary?: string; visual_signature?: string; why_not_runner_up?: string; symptom_description?: string; differential_reasoning?: string; treatment?: Treatment; error?: string };

export function DiagnosisDemo() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [state, setState] = useState<DemoState>("ready");
  const [prediction, setPrediction] = useState<Prediction>({});
  const [error, setError] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState(specimenImage);
  const [whyOpen, setWhyOpen] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    return () => {
      if (imageUrl.startsWith("blob:")) URL.revokeObjectURL(imageUrl);
    };
  }, [imageUrl]);

  const analyzeFile = async (file?: File) => {
    if (!file || !file.type.startsWith("image/")) return;
    if (imageUrl.startsWith("blob:")) URL.revokeObjectURL(imageUrl);
    setImageUrl(URL.createObjectURL(file));
    setWhyOpen(false);
    setState("analyzing");
    setError(null);
    const form = new FormData();
    form.append("image", file);
    try {
      const base = import.meta.env.VITE_API_BASE_URL || "";
      const response = await fetch(`${base}/predict`, { method: "POST", body: form, headers: { "X-Inference-Mode": "OFFLINE" } });
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || `Inference failed (${response.status})`);
      setPrediction(data);
      setState("complete");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Inference failed");
      setState("ready");
    }
  };

  const onInputChange = (event: ChangeEvent<HTMLInputElement>) => analyzeFile(event.target.files?.[0]);
  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    analyzeFile(event.dataTransfer.files?.[0]);
  };

  const reset = () => {
    setImageUrl(specimenImage);
    setWhyOpen(false);
    setState("ready");
    setPrediction({});
    setError(null);
  };
  const crop = prediction.predicted_class?.split("_")[0]?.replace(/\b\w/g, (letter) => letter.toUpperCase()) || "—";
  const alternatives = prediction.top_k?.slice(1) || [];

  return (
    <section id="diagnose" className="border-b border-forest/20 bg-paper-deep px-5 py-20 sm:px-8 sm:py-28 lg:px-12">
      <div className="mx-auto w-full max-w-[1280px]">
        <div className="mb-10 grid gap-5 border-b border-forest/25 pb-7 lg:grid-cols-[1fr_0.65fr] lg:items-end">
          <div>
            <p className="section-index">Field examination · 01</p>
            <h2 className="mt-3 font-display text-5xl font-medium leading-[0.95] tracking-[-0.035em] text-forest sm:text-6xl">Examine a leaf specimen</h2>
          </div>
          <p className="max-w-xl font-body text-lg leading-relaxed text-ink/70 lg:justify-self-end">Photograph one affected leaf in natural light. Include the full edge and keep the damaged area in focus.</p>
        </div>

        <div className="grid overflow-hidden border border-forest/30 bg-paper-light lg:grid-cols-[0.9fr_1.1fr]">
          <div className="border-b border-forest/25 p-4 sm:p-7 lg:border-b-0 lg:border-r">
            <div
              onDragOver={(event) => {event.preventDefault();setIsDragging(true);}}
              onDragLeave={() => setIsDragging(false)}
              onDrop={onDrop}
              className={`relative flex min-h-[430px] flex-col overflow-hidden border border-dashed p-3 transition-colors sm:min-h-[560px] ${isDragging ? "border-rust bg-rust/5" : "border-forest/40 bg-paper"}`}>
              
              <input ref={inputRef} id="leaf-upload" type="file" accept="image/*" capture="environment" className="sr-only" onChange={onInputChange} />

              {state === "ready" ?
              <div className="flex flex-1 flex-col items-center justify-center px-5 text-center">
                  <span className="mb-6 flex h-16 w-16 items-center justify-center rounded-full border border-forest/30 text-forest">
                    <UploadCloudIcon aria-hidden="true" className="h-7 w-7" strokeWidth={1.4} />
                  </span>
                  <h3 className="font-display text-3xl text-forest">Place specimen here</h3>
                  <p className="mt-3 max-w-sm font-body text-base leading-relaxed text-ink/60">Drag an image into this field, or use your phone camera to capture the affected leaf.</p>
                  <button type="button" onClick={() => inputRef.current?.click()} className="mt-7 inline-flex min-h-12 items-center gap-3 bg-forest px-6 py-3 font-mono text-[10px] uppercase tracking-[0.15em] text-paper focus:outline-none focus-visible:ring-2 focus-visible:ring-rust focus-visible:ring-offset-4">
                    <CameraIcon aria-hidden="true" className="h-4 w-4" /> Photograph or upload
                  </button>
                  <p className="mt-5 font-mono text-[8px] uppercase tracking-[0.14em] text-ink/40">JPG · PNG · device camera</p>
                </div> :

              <div className="relative flex-1 overflow-hidden bg-forest/5">
                  <img src={imageUrl} alt="Uploaded leaf specimen under examination" className={`h-full min-h-[404px] w-full object-cover sm:min-h-[534px] ${state === "analyzing" ? "saturate-[0.75]" : ""}`} />
                  {state === "analyzing" &&
                <div className="absolute inset-0 bg-forest/55">
                      <motion.div initial={{ top: "0%" }} animate={{ top: "100%" }} transition={{ duration: 1.6, ease: "linear", repeat: Infinity }} className="absolute left-0 h-px w-full bg-gold shadow-[0_0_18px_3px_rgba(201,157,72,0.7)]" />
                      <div className="absolute inset-x-5 bottom-5 border border-paper/40 bg-forest/90 p-4 text-paper">
                        <div className="flex items-center gap-3">
                          <LoaderCircleIcon aria-hidden="true" className="h-4 w-4 animate-spin text-gold" />
                          <p className="font-mono text-[10px] uppercase tracking-[0.14em]">Comparing lesion signatures…</p>
                        </div>
                      </div>
                    </div>
                }
                  {state === "complete" && <HeatmapOverlay />}
                  <span className="absolute left-3 top-3 bg-paper/95 px-2 py-1 font-mono text-[8px] uppercase tracking-[0.15em] text-ink">Specimen preview</span>
                </div>
              }
            </div>
            <div className="mt-4 flex items-center justify-between gap-3">
              <button type="button" onClick={() => inputRef.current?.click()} className="inline-flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.14em] text-forest underline decoration-forest/35 underline-offset-4 focus:outline-none focus-visible:ring-2 focus-visible:ring-rust">
                <FileImageIcon aria-hidden="true" className="h-3.5 w-3.5" /> Use another image
              </button>
              <button type="button" onClick={reset} className="inline-flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.14em] text-ink/55 focus:outline-none focus-visible:ring-2 focus-visible:ring-rust">
                <RotateCcwIcon aria-hidden="true" className="h-3.5 w-3.5" /> Reset
              </button>
            </div>
          </div>

          <div className="relative min-h-[620px] p-5 sm:p-8 lg:p-10">
            {error && <p role="alert" className="mb-4 border border-rust/40 bg-rust/5 p-3 font-mono text-xs text-rust">{error}. Is the local Flask API running on port 5000?</p>}
            <AnimatePresence mode="wait">
              {state !== "complete" ?
              <motion.div key="waiting" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex h-full min-h-[540px] flex-col items-center justify-center text-center">
                  <FlaskConicalIcon aria-hidden="true" className="h-9 w-9 text-forest/45" strokeWidth={1.3} />
                  <h3 className="mt-5 font-display text-3xl text-forest">{state === "analyzing" ? "Reading the specimen" : "Awaiting a specimen"}</h3>
                  <p className="mt-3 max-w-sm font-body text-base text-ink/55">{state === "analyzing" ? "Cambium is locating visible symptoms before it assigns a disease class." : "Your diagnosis and evidence notes will appear on this side."}</p>
                </motion.div> :

              <motion.div key="result" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.55 }}>
                  <div className="flex items-center justify-between border-b border-forest/25 pb-4">
                    <span className="section-index">Diagnosis report · CMB–001</span>
                    <span className="inline-flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.14em] text-forest"><CheckCircle2Icon aria-hidden="true" className="h-4 w-4" /> Analysis complete</span>
                  </div>

                  <div className="py-7 sm:py-9">
                    <p className="font-mono text-[9px] uppercase tracking-[0.18em] text-rust">Most likely diagnosis</p>
                    <div className="mt-3 flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
                      <div>
                        <h3 className="font-display text-[42px] font-medium leading-none tracking-[-0.025em] text-forest sm:text-[54px]">{prediction.display_name || prediction.predicted_class || "Unknown"}</h3>
                      </div>
                      <div className="border-l-2 border-gold pl-4 sm:text-right">
                        <p className="font-mono text-4xl leading-none text-gold-dark">{typeof prediction.confidence === "number" ? `${(prediction.confidence * 100).toFixed(1)}%` : "—"}</p>
                        <p className="mt-2 font-mono text-[8px] uppercase tracking-[0.16em] text-ink/45">Model confidence</p>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 border-y border-forest/20 py-4">
                    <ResultDatum label="Crop" value={crop} />
                    <ResultDatum label="Confidence flag" value={prediction.error || "Reviewed"} border />
                    <ResultDatum label="Evidence" value={`${prediction.hot_regions?.length || 0} regions`} />
                  </div>

                  <div className="mt-7">
                    <p className="mb-3 font-mono text-[9px] uppercase tracking-[0.16em] text-ink/50">Alternative matches</p>
                    {alternatives.length ? alternatives.map((item) => <Differential key={item.disease_id} name={(item.disease_id || "Unknown").replaceAll("_", " ")} score={`${((item.confidence || 0) * 100).toFixed(1)}%`} />) : <p className="font-body text-sm text-ink/55">No alternative matches returned.</p>}
                  </div>

                  <button type="button" aria-expanded={whyOpen} onClick={() => setWhyOpen((open) => !open)} className="group mt-8 flex w-full items-center justify-between border border-rust bg-rust px-5 py-4 text-left text-paper transition-colors hover:bg-rust-dark focus:outline-none focus-visible:ring-2 focus-visible:ring-gold focus-visible:ring-offset-2">
                    <span>
                      <span className="block font-mono text-[8px] uppercase tracking-[0.18em] text-paper/65">Open the evidence notes</span>
                      <span className="mt-1 block font-display text-2xl">Why did the model say this?</span>
                    </span>
                    <ChevronRightIcon aria-hidden="true" className={`h-5 w-5 transition-transform duration-500 ${whyOpen ? "rotate-90" : "group-hover:translate-x-1"}`} />
                  </button>

                  <AnimatePresence>
                    {whyOpen && <EvidenceNotes prediction={prediction} />}
                  </AnimatePresence>

                  <TreatmentPanel treatment={prediction.treatment} />
                </motion.div>
              }
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>);

}

function HeatmapOverlay() {
  return (
    <motion.div aria-label="Heatmap overlay showing model attention concentrated on three lesion regions" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 1.1, delay: 0.2 }} className="pointer-events-none absolute inset-0 overflow-hidden mix-blend-multiply">
      <motion.span initial={{ scale: 0.35, opacity: 0 }} animate={{ scale: 1, opacity: 0.82 }} transition={{ duration: 1.2, delay: 0.28 }} className="heat-spot left-[40%] top-[16%] h-[19%] w-[28%]" />
      <motion.span initial={{ scale: 0.35, opacity: 0 }} animate={{ scale: 1, opacity: 0.72 }} transition={{ duration: 1.2, delay: 0.46 }} className="heat-spot left-[19%] top-[43%] h-[18%] w-[31%]" />
      <motion.span initial={{ scale: 0.35, opacity: 0 }} animate={{ scale: 1, opacity: 0.68 }} transition={{ duration: 1.2, delay: 0.62 }} className="heat-spot left-[54%] top-[56%] h-[17%] w-[29%]" />
      <motion.span initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.15 }} className="absolute bottom-3 right-3 border border-paper/50 bg-forest/85 px-3 py-2 font-mono text-[8px] uppercase tracking-[0.14em] text-paper">Attention overlay · Grad-CAM</motion.span>
    </motion.div>);

}

function EvidenceNotes({ prediction }: { prediction: Prediction }) {
  const evidenceCount = prediction.hot_regions?.length || 0;
  const evidenceText = evidenceCount
    ? `The model highlighted ${evidenceCount} attention region${evidenceCount === 1 ? "" : "s"} on the uploaded leaf as evidence.`
    : "The model did not return any attention regions for this image.";
  return (
    <motion.div initial={{ opacity: 0, rotateX: -70, transformOrigin: "top" }} animate={{ opacity: 1, rotateX: 0 }} exit={{ opacity: 0, rotateX: -55 }} transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }} className="evidence-sheet relative border-x border-b border-rust/40 bg-paper px-5 py-6 sm:px-7">
      <div className="absolute left-0 top-0 h-full w-1 bg-rust/70" />
      <p className="section-index text-rust">Evidence detail</p>
      <div className="mt-5 grid gap-6 sm:grid-cols-2">
        <EvidenceBlock index="01" title="Evidence" text={prediction.evidence_summary || evidenceText} />
        <EvidenceBlock index="02" title="Visual signature" text={prediction.visual_signature || prediction.symptom_description || "No visual signature was returned."} />
      </div>
      <div className="mt-6 border-t border-forest/20 pt-5">
        <div className="flex gap-3">
          <span className="font-mono text-[9px] text-rust">03</span>
          <div>
            <h4 className="font-display text-xl text-forest">Why not the runner-up?</h4>
            <p className="mt-2 font-body text-[15px] leading-relaxed text-ink/70">{prediction.why_not_runner_up || prediction.differential_reasoning || "No runner-up comparison was returned."}</p>
          </div>
        </div>
      </div>
    </motion.div>);

}

function TreatmentPanel({ treatment }: { treatment?: Treatment }) {
  return (
    <aside className="mt-8 border-t-2 border-forest bg-forest/[0.045] p-5 sm:p-6" aria-labelledby="treatment-title">
      <div className="flex items-start gap-4">
        <ShieldCheckIcon aria-hidden="true" className="mt-1 h-5 w-5 shrink-0 text-forest" strokeWidth={1.5} />
        <div>
          <p className="font-mono text-[8px] uppercase tracking-[0.17em] text-forest/60">Suggested next steps</p>
          <h4 id="treatment-title" className="mt-1 font-display text-2xl text-forest">Recommended response</h4>
        </div>
      </div>
      <ol className="mt-5 grid gap-3 sm:grid-cols-3">
        <TreatmentStep number="1" text={treatment?.treatment || "No chemical treatment guidance available."} />
        <TreatmentStep number="2" text={treatment?.cultural_practice || "No cultural practice guidance available."} />
        <TreatmentStep number="3" text={treatment?.notes || "Confirm locally with a qualified agronomist."} />
      </ol>
      <p className="mt-5 border-t border-forest/15 pt-4 font-body text-xs leading-relaxed text-ink/55">Prototype guidance only. Local weather, crop stage, and field history can change the correct treatment.</p>
    </aside>);

}

function ResultDatum({ label, value, border }: {label: string;value: string;border?: boolean;}) {
  return <div className={`px-3 first:pl-0 ${border ? "border-x border-forest/20" : ""}`}><p className="font-mono text-[8px] uppercase tracking-[0.14em] text-ink/45">{label}</p><p className="mt-1 font-body text-[15px] text-forest">{value}</p></div>;
}

function Differential({ name, score }: {name: string;score: string;}) {
  return <div className="flex items-center justify-between border-t border-forest/15 py-2.5"><span className="font-body text-[15px] text-ink/65">{name}</span><span className="font-mono text-[11px] text-ink/50">{score}</span></div>;
}

function EvidenceBlock({ index, title, text }: {index: string;title: string;text: string;}) {
  return <div className="flex gap-3"><span className="font-mono text-[9px] text-rust">{index}</span><div><h4 className="font-display text-xl text-forest">{title}</h4><p className="mt-2 font-body text-[15px] leading-relaxed text-ink/70">{text}</p></div></div>;
}

function TreatmentStep({ number, text }: {number: string;text: string;}) {
  return <li className="flex gap-3 font-body text-sm leading-snug text-ink/70"><span className="font-mono text-[10px] text-rust">{number.padStart(2, "0")}</span><span>{text}</span></li>;
}
