const datasetUrl = "https://data.mendeley.com/datasets/6k4g25fhzg/1";

const researchDetails = [
  {
    title: "Dataset selection: why Mendeley?",
    body: "This project explores a binary research task using an adult EEG dataset whose source documentation explicitly identifies ADHD and healthy-control groups. The Mendeley record describes 79 adults, recordings at 256 Hz during eyes-open and eyes-closed rest, cognitive challenge, and Omni-harmonic listening, organized in four MATLAB files. Its versioned public record provides the original source, methods, and download access so visitors can inspect the same material. These documented properties make it relevant to this project’s exploratory question; they do not establish clinical usefulness or guarantee that every stored slot is a distinct participant. The publisher also notes a corrupted female-ADHD signal.",
  },
  {
    title: "Dataset metadata and structure",
    body: "Each file is a MATLAB cell array organized as 11 task cells. Each task cell contains recording slots, samples, and two channel slots. The file prefix identifies the documented sex and group category; the storage slot is only a position in that file’s array, not a verified participant identity. Mendeley reports 79 participants, while the four arrays contain 80 storage slots in total; the publisher notes one corrupted female-ADHD signal. The source files do not contain a participant identity crosswalk.",
  },
  {
    title: "How to use the dataset",
    body: "The application links to the source; it does not download dataset files from Mendeley for you. Open the original dataset record, read its metadata and task documentation, locate the four MATLAB files, and download the file you need. Return to Drishti Detect and upload that .mat file. Inspect the available recording, then choose its appropriate Cell and storage slot. The dataset page explains the source files and task cells; the application’s upload and inspection workflow lets you select a recording from a file you downloaded.",
  },
  {
    title: "Research methodology",
    body: "For supported recordings, the application ingests the selected EEG data, applies the checkpoint’s preprocessing (a fourth-order, zero-phase Butterworth 0.5–40 Hz bandpass, one-second edge trim, then complete non-overlapping four-second epochs), and extracts 40 handcrafted features per epoch. The inference model combines a Transformer representation of the two-channel EEG epoch with a separate handcrafted-feature representation, then classifies ADHD versus Control. Results include a recording-level prediction and scores, plus predictions and summaries for processed epochs. The research checkpoint was trained on Cell 1 data; other cells are not established as compatible by the project’s verification.",
  },
  {
    title: "Understanding results and limitations",
    body: "A prediction is the output of this model for the selected recording. Epoch-level results show model outputs for the accepted signal segments; they are not separate diagnoses. Recording-level scores summarize model outputs and are not calibrated clinical probabilities. This is a research prototype, not a diagnostic tool or clinically validated system. Participant identities have not been independently confirmed from storage slots, and current evaluation does not establish participant-independent generalization. Dataset documentation and recording quality also limit what can be concluded.",
  },
];

const questions = [
  ["Can this application diagnose ADHD?", "No. It is a research prototype and is not intended for diagnosis or treatment decisions."],
  ["Why might a recording produce incomplete results?", "A selected task or slot may be unsupported by the current model, or the signal may not contain enough usable data for complete epochs. Check the selected Cell and slot and any messages shown by the application."],
  ["What does an unavailable value mean?", "That value was not returned or saved for this result. It should not be read as zero."],
  ["Are storage slots actual participant IDs?", "No. They are array positions; the source does not provide a verified identity crosswalk."],
  ["Can I interpret model outputs as clinical probabilities?", "No. They are model scores, not calibrated clinical probabilities or an individual’s chance of having ADHD."],
];

export function ResearchGuide() {
  return <section className="mx-auto max-w-5xl px-5 pb-12 pt-8 sm:px-8">
    <div className="overflow-hidden rounded-3xl border border-slate-200 bg-white shadow-sm">
      <div className="bg-gradient-to-br from-[#172b4d] to-[#245b68] px-6 py-8 text-white sm:px-9 sm:py-10">
        <p className="text-xs font-bold uppercase tracking-[0.18em] text-teal-200">Visitor guide</p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">Explore the research, step by step</h1>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-100 sm:text-base">A concise introduction, with expandable details on the dataset, methods, and results.</p>
      </div>
      <div className="grid gap-5 p-5 sm:p-8">
        <article className="rounded-2xl border border-teal-100 bg-teal-50/60 p-5 sm:p-6">
          <h2 className="text-xl font-bold text-slate-900">Beginner’s guide</h2>
          <p className="mt-3 text-sm leading-6 text-slate-700">Drishti Detect is a research workspace for exploring EEG recordings from adults with ADHD and healthy controls. It asks whether patterns in these signals can help a model distinguish the two dataset groups. EEG measures changing electrical activity at the scalp, giving researchers a signal to study over time. The application lets visitors upload and inspect recordings, run the research model, and view its outputs.</p>
        </article>

        <section aria-labelledby="research-details-heading">
          <div className="mb-3"><h2 id="research-details-heading" className="text-xl font-bold text-slate-900">Research details</h2><p className="mt-1 text-sm text-slate-600">Open a topic to explore the source data, workflow, and research context.</p></div>
          <div className="space-y-2">{researchDetails.map((item) => <details key={item.title} className="group rounded-xl border border-slate-200 bg-white open:border-teal-200 open:bg-teal-50/30"><summary className="flex min-h-12 cursor-pointer list-none items-center justify-between gap-4 px-4 py-3 font-semibold text-slate-800 marker:hidden">{item.title}<span aria-hidden="true" className="text-lg text-teal-700 group-open:rotate-45">+</span></summary><div className="border-t border-slate-100 px-4 py-3 text-sm leading-6 text-slate-700">
            {item.title === "Dataset selection: why Mendeley?" && <p className="mb-3"><a className="inline-flex min-h-11 items-center rounded-lg bg-teal-800 px-4 font-semibold text-white underline decoration-white/70 underline-offset-2 hover:bg-teal-900 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-offset-2" href={datasetUrl} target="_blank" rel="noopener noreferrer">Open the original Mendeley dataset ↗</a></p>}
            <p>{item.body}</p>
            {item.title === "Dataset metadata and structure" && <div className="mt-4 overflow-x-auto"><table className="w-full border-collapse text-left"><caption className="sr-only">Mendeley MATLAB files and their documented recording groups</caption><thead><tr className="border-b border-slate-200"><th scope="col" className="px-3 py-2 font-semibold">MATLAB file</th><th scope="col" className="px-3 py-2 font-semibold">Recording group</th></tr></thead><tbody>{[["FC.mat", "Female Controls"], ["MC.mat", "Male Controls"], ["FADHD.mat", "Female ADHD"], ["MADHD.mat", "Male ADHD"]].map(([file, group]) => <tr key={file} className="border-b border-slate-100"><th scope="row" className="px-3 py-2 font-mono text-teal-900">{file}</th><td className="px-3 py-2">{group}</td></tr>)}</tbody></table></div>}
            {item.title === "How to use the dataset" && <ol className="mt-3 list-inside list-decimal space-y-1">{["Open the original Mendeley dataset link above.", "Read the dataset metadata and task documentation.", "Locate the four MATLAB files.", "Download the required file from Mendeley.", "Return to Drishti Detect.", "Upload the .mat file.", "Inspect the available recording and select its Cell and storage slot."].map((step) => <li key={step}>{step}</li>)}</ol>}
          </div></details>)}</div>
        </section>

        <section aria-labelledby="faq-heading">
          <div className="mb-3"><h2 id="faq-heading" className="text-xl font-bold text-slate-900">Frequently asked questions</h2><p className="mt-1 text-sm text-slate-600">Quick answers to common visitor questions.</p></div>
          <div className="space-y-2">{questions.map(([question, answer]) => <details key={question} className="group rounded-xl border border-slate-200 bg-white"><summary className="flex min-h-12 cursor-pointer list-none items-center justify-between gap-4 px-4 py-3 text-sm font-semibold text-slate-800 marker:hidden">{question}<span aria-hidden="true" className="text-lg text-slate-500 group-open:rotate-45">+</span></summary><p className="border-t border-slate-100 px-4 py-3 text-sm leading-6 text-slate-700">{answer}</p></details>)}</div>
        </section>
      </div>
    </div>
  </section>;
}
