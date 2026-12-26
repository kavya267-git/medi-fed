"""The agent's "Predict" window: the global model, used on new patients, on this computer.

The patient's values, the prediction and its explanation stay on this machine; nothing here talks to the server.
"""

from __future__ import annotations

import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, Optional

from ml.common.tabular import tabular_schema
from ml.prediction.local import DISCLAIMER, format_value

LABELS = {
    "ehr": "EHR adverse outcome",
    "diabetes": "Diabetes",
    "ecg": "ECG heartbeat class",
    "xray": "Chest X-ray finding (experimental)",
}
#: Side, in pixels, of the X-ray and heat-map pictures shown in the window.
XRAY_DISPLAY = 256
RISK = "#a3261b"
CALM = "#2a7a57"


def model_title(modality: str, info: dict) -> str:
    version = info.get("model_version")
    shown = f"v{version}" if version is not None else "version unknown"
    return f"{LABELS.get(modality, modality)} · global model {shown} ({info.get('architecture') or 'model'})"


class PredictWindow:
    def __init__(self, parent: tk.Tk, session, data_dir: Callable[[], str], run_in_background, log: Callable[[str], None]):
        self.session = session
        self.data_dir = data_dir
        self.run_in_background = run_in_background
        self.log = log
        self.entries: Dict[str, tk.StringVar] = {}

        self.top = tk.Toplevel(parent)
        self.top.title("Predict with the global model")
        self.top.minsize(720, 640)
        self.top.geometry("780x820")
        outer = ttk.Frame(self.top, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Predict for a new patient", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Uses the latest global model saved on this computer. The values you enter and the result stay "
            "here; nothing is sent to the server.",
            style="Muted.TLabel",
            wraplength=680,
        ).pack(anchor="w", pady=(2, 6))
        tk.Label(outer, text=DISCLAIMER, fg="#8a5a00", wraplength=680, justify="left", font=("Segoe UI", 9, "bold")).pack(
            anchor="w", pady=(0, 10)
        )

        chooser = ttk.Frame(outer)
        chooser.pack(fill="x")
        ttk.Label(chooser, text="Model").pack(side="left")
        self.models = dict(session.saved_models())
        ecg_info = session.ecg_model_info()
        if ecg_info:
            self.models["ecg"] = ecg_info
        xray_info = session.xray_model_info()
        if xray_info:
            self.models["xray"] = xray_info
        self.xray_pictures = []  # keeps the Tk images alive while they are shown
        self._xray_tmp = None
        self.ecg_beats = None
        self.ecg_results = None
        self.choice = tk.StringVar()
        self.titles = {model_title(m, info): m for m, info in self.models.items()}
        self.combo = ttk.Combobox(chooser, textvariable=self.choice, values=list(self.titles), state="readonly", width=60)
        self.combo.pack(side="left", padx=8)
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._build_form())
        self.model_note = ttk.Label(outer, text="", style="Muted.TLabel", wraplength=680)
        self.model_note.pack(anchor="w", pady=(4, 8))

        self.form = ttk.Frame(outer)
        self.form.pack(fill="x")

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=10)
        self.predict_button = ttk.Button(buttons, text="Predict", command=self.predict)
        self.predict_button.pack(side="left")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left", padx=8)
        self.score_button = ttk.Button(buttons, text="Score a CSV file…", command=self.score_file)
        self.score_button.pack(side="left")

        self.headline = tk.Label(outer, text="", font=("Segoe UI", 14, "bold"), anchor="w", justify="left", wraplength=700)
        self.headline.pack(fill="x")
        result_box = ttk.Frame(outer)
        result_box.pack(fill="both", expand=True, pady=(6, 0))
        self.details = tk.Text(result_box, height=12, wrap="word", font=("Segoe UI", 10), state="disabled", relief="flat")
        scrollbar = ttk.Scrollbar(result_box, orient="vertical", command=self.details.yview)
        self.details.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.details.pack(side="left", fill="both", expand=True)

        if self.titles:
            self.combo.current(0)
            self._build_form()
        else:
            self.model_note.configure(
                text="No global model for EHR, diabetes, ECG or X-ray on this computer yet. Connect, take part in a round, and "
                "the agent keeps the model the round produces."
            )
            self.predict_button.configure(state="disabled")

    # ------------------------------------------------------------ form
    @property
    def modality(self) -> Optional[str]:
        return self.titles.get(self.choice.get())

    def _build_form(self) -> None:
        for child in self.form.winfo_children():
            child.destroy()
        self.entries = {}
        modality = self.modality
        if modality is None:
            return
        info = self.models[modality]
        notes = []
        if info.get("local_f1") is not None:
            notes.append(f"F1 on your held-out records when saved: {info['local_f1']:.2f}")
        if info.get("local_data_simulated"):
            notes.append("your training data for this model was SIMULATED")
        if info.get("downloaded_at"):
            notes.append(f"saved {info['downloaded_at']}")
        self.model_note.configure(text=" · ".join(notes))
        self.score_button.configure(text="Score a CSV file…")
        if modality == "xray":
            self._build_xray_form()
            return
        if modality == "ecg":
            self._build_ecg_form()
            return
        self.predict_button.configure(text="Predict")
        schema = tabular_schema(modality)
        columns = 2
        for index, feature in enumerate(schema.features):
            row, column = divmod(index, columns)
            ttk.Label(self.form, text=f"{feature.label} ({feature.unit})").grid(
                row=row, column=column * 2, sticky="w", padx=(0 if column == 0 else 18, 6), pady=3
            )
            variable = tk.StringVar()
            ttk.Entry(self.form, textvariable=variable, width=12).grid(row=row, column=column * 2 + 1, sticky="w", pady=3)
            self.entries[feature.name] = variable
        hint = (
            "Leave a box empty if it was not measured: the agent estimates it from your own training records."
            if self.data_dir()
            else "Fill every box (choose your data folder to let the agent estimate missing values)."
        )
        ttk.Label(self.form, text=hint, style="Muted.TLabel", wraplength=680).grid(
            row=(len(schema.features) + 1) // columns + 1, column=0, columnspan=4, sticky="w", pady=(6, 0)
        )
        self._show("", "", None)

    # ------------------------------------------------------------ ECG
    def _build_ecg_form(self) -> None:
        self.predict_button.configure(text="Open heartbeat file…", state="normal")
        ttk.Label(
            self.form,
            text="Choose a file of single heartbeats: one beat per row, 187 samples at 125 Hz, optionally followed by "
            "pre-RR, post-RR and local RR (each relative to the patient's average RR) and/or a reference label. "
            "The global model labels every beat as N (normal), S (supraventricular ectopic), V (ventricular "
            "ectopic) or F (fusion). Without RR intervals a regular rhythm is assumed, and early beats are missed "
            "more often.",
            style="Muted.TLabel",
            wraplength=680,
        ).pack(anchor="w")
        row = ttk.Frame(self.form)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Show beat").pack(side="left")
        self.beat_no = tk.IntVar(value=1)
        self.beat_spin = ttk.Spinbox(row, from_=1, to=1, textvariable=self.beat_no, width=8, command=self._draw_beat)
        self.beat_spin.pack(side="left", padx=6)
        self.beat_spin.bind("<Return>", lambda _e: self._draw_beat())
        self.canvas = tk.Canvas(self.form, width=680, height=170, bg="white", highlightthickness=1,
                                highlightbackground="#c9d3e0")
        self.canvas.pack(fill="x", pady=6)
        self._show("", "", None)

    def open_ecg(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Choose a file of heartbeats",
            filetypes=[("Heartbeat files", "*.csv *.npy *.npz"), ("All files", "*.*")],
        )
        if not chosen:
            return
        source = Path(chosen)
        target = source.with_name(f"{source.stem}_ecg_predictions.csv")
        self.predict_button.configure(state="disabled")
        self._show("Labelling the heartbeats…", "", None)

        def work():
            from ml.prediction.ecg import read_beats

            beats, labels, rr_given = read_beats(source)
            predictor = self.session.ecg_predictor()
            table, summary = predictor.score(beats, labels, rr_given)
            table.to_csv(target, index=False)
            first = predictor.predict_beats(beats[:1])[0]
            return beats, table, summary, first

        def done(result, error):
            self.predict_button.configure(state="normal")
            if error:
                self._show("Cannot label the heartbeats", str(error), RISK)
                return
            beats, table, summary, _first = result
            self.ecg_beats, self.ecg_results = beats, table
            self.beat_spin.configure(to=len(beats))
            self.beat_no.set(1)
            self._render_ecg(summary, target)
            self._draw_beat()
            self.log(f"labelled {len(beats)} heartbeat(s) from {source.name} on this computer; nothing was sent")

        self.run_in_background(work, done)

    def _render_ecg(self, summary: dict, target: Path) -> None:
        from ml.prediction.ecg import NAMES, describe_summary

        abnormal = summary["abnormal"]
        headline = describe_summary(summary)
        lines = []
        if "agreement" in summary:
            lines.append(
                f"The file had reference labels: the model agreed on {summary['agreement']:.0%} of "
                f"{summary['reference_beats']} beats."
            )
        if not summary.get("rr_given", True):
            lines.append("This file has no RR intervals, so a regular rhythm was assumed for every beat.")
        lines.append("First beats:")
        for _, r in self.ecg_results.head(12).iterrows():
            region = f", key region {r['key_region_ms']} ms" if r["key_region_ms"] else ""
            ref = f" (reference {r['reference']})" if "reference" in r and r["reference"] else ""
            lines.append(f"   • Beat {r['beat']}: {r['prediction']} – {NAMES[r['prediction']]} "
                         f"({r['confidence']:.0%}){region}{ref}")
        lines.append(f"\nAll results written to:\n{target}")
        lines.append("Key region: the part of the beat that, when flattened, lowered the predicted class's "
                     "probability the most (occlusion sensitivity), shaded on the plot.")
        model = summary["model"]
        lines.append(f"Model: {model.get('architecture')} v{model.get('version')} from {model.get('round_id')}.")
        if model.get("trained_on_simulated_data"):
            lines.append("This hospital's training data for this model was SIMULATED.")
        lines.append(f"\n{summary['disclaimer']}")
        self._show(headline, "\n".join(lines), RISK if abnormal else CALM)

    def _draw_beat(self) -> None:
        if self.ecg_beats is None or not hasattr(self, "canvas"):
            return
        from ml.prediction.ecg import NAMES

        try:
            index = max(1, min(int(self.beat_no.get()), len(self.ecg_beats))) - 1
        except (tk.TclError, ValueError):
            return
        row = self.ecg_beats[index]
        beat = row[:187]
        result = self.session.ecg_predictor().predict_beats(row.reshape(1, -1))[0]
        c = self.canvas
        c.delete("all")
        w, h, pad = int(c.winfo_width() or 680), 170, 14
        w = max(w, 400)
        lo, hi = float(beat.min()), float(beat.max())
        span = hi - lo or 1.0
        xs = [pad + i * (w - 2 * pad) / (len(beat) - 1) for i in range(len(beat))]
        ys = [h - pad - (v - lo) / span * (h - 2 * pad - 18) for v in beat]
        e = result["explanation"]
        if e:
            c.create_rectangle(xs[e["start_sample"]], 22, xs[min(e["end_sample"], len(beat) - 1)], h - pad,
                               fill="#f6dccb", outline="")
        c.create_line(*[v for xy in zip(xs, ys) for v in xy], fill="#1f4e8c", width=2)
        colour = CALM if result["code"] == "N" else RISK
        c.create_text(pad, 10, anchor="w", fill=colour, font=("Segoe UI", 10, "bold"),
                      text=f"Beat {index + 1}: {result['code']} – {NAMES[result['code']]} ({result['confidence']:.0%})")
        if e:
            rr = e["rr"]
            c.create_text(w - pad, 10, anchor="e", fill="#8a5a00", font=("Segoe UI", 9),
                          text=f"key region {e['start_ms']}–{e['end_ms']} ms · RR pre {rr['pre_rr']:.2f}, "
                               f"post {rr['post_rr']:.2f} · rhythm effect {e['rhythm_drop']:+.2f}")

    # ------------------------------------------------------------ X-ray
    def _build_xray_form(self) -> None:
        self.predict_button.configure(text="Open X-ray image…", state="normal")
        self.score_button.configure(text="Score a folder of X-rays…")
        ttk.Label(
            self.form,
            text="Choose a frontal chest X-ray (PNG, JPEG, BMP or TIFF; DICOM if pydicom is installed). It is turned "
            "into greyscale and resized to the size of your own X-ray training images, and the global model says "
            "whether a finding is likely. The heat map shows the regions that drove that answer (Grad-CAM, or "
            "occlusion sensitivity when the model does not run on PyTorch). The image and the result stay on this "
            "computer. Experimental, tested on simulated images only: the model's BatchNorm statistics are refreshed "
            "on your own X-ray training images first; even so it needs 3 to 6 rounds before it tells the classes "
            "apart, and with fewer it answers \"No finding\" for every image, with no heat map.",
            style="Muted.TLabel",
            wraplength=680,
        ).pack(anchor="w")
        pictures = ttk.Frame(self.form)
        pictures.pack(fill="x", pady=(8, 0))
        self.xray_labels = []
        for column, caption in enumerate(("X-ray", "Heat map: regions that drove the prediction")):
            cell = ttk.Frame(pictures)
            cell.grid(row=0, column=column, padx=(0 if column == 0 else 16, 0), sticky="n")
            picture = tk.Label(cell, width=XRAY_DISPLAY // 8, height=XRAY_DISPLAY // 16, bg="#e8edf3")
            picture.pack()
            ttk.Label(cell, text=caption, style="Muted.TLabel", wraplength=XRAY_DISPLAY).pack(anchor="w", pady=(2, 0))
            self.xray_labels.append(picture)
        self._show("", "", None)

    def _xray_folder(self) -> Optional[Path]:
        folder = self.data_dir()
        return Path(folder) if folder else None

    def _xray_tmpdir(self) -> Path:
        if self._xray_tmp is None:
            self._xray_tmp = Path(tempfile.mkdtemp(prefix="medifed-xray-"))
        return self._xray_tmp

    def open_xray(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Choose a chest X-ray",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.dcm"), ("All files", "*.*")],
        )
        if not chosen:
            return
        source = Path(chosen)
        folder = self._xray_folder()
        tmp = self._xray_tmpdir()
        self.predict_button.configure(state="disabled")
        self._show("Looking at the X-ray…", "", None)

        def work():
            from ml.prediction.xray import image_png, overlay_png

            predictor = self.session.xray_predictor(folder)
            # Writes <file>_xray_predictions.csv and, unless the heat map is empty, <file>_gradcam.png next to the image.
            result = predictor.predict_file(source)
            original = result["original"]  # shown with its own shape, the heat map scaled back onto it
            shown = image_png(original, tmp / "xray.png", XRAY_DISPLAY)
            heat = None  # an empty heat map is said in words, not shown as an all-blue overlay
            if not result["explanation"]["empty"]:
                heat = overlay_png(original, result["explanation"]["heatmap"], tmp / "gradcam.png", XRAY_DISPLAY)
            return result, shown, heat, predictor.size

        def done(result, error):
            self.predict_button.configure(state="normal")
            if error:
                self._show("Cannot read or classify the X-ray", str(error), RISK)
                return
            outcome, shown, heat, size = result
            self.xray_result = outcome
            self._show_pictures(shown, heat, outcome["heatmap_note"])
            self._render_xray(outcome, source, size)
            self.log(f"X-ray {source.name} classified on this computer ({outcome['explanation']['kind']}); "
                     "nothing was sent")

        self.run_in_background(work, done)

    def _show_pictures(self, shown: Path, heat: Optional[Path], no_heat_text: str = "") -> None:
        """The X-ray, and beside it the heat-map overlay or, when the heat map is empty, ``no_heat_text``."""
        self.xray_pictures = [tk.PhotoImage(file=str(png)) for png in (shown, heat) if png is not None]
        labels = getattr(self, "xray_labels", [])
        if labels:
            labels[0].configure(image=self.xray_pictures[0], text="", width=XRAY_DISPLAY, height=XRAY_DISPLAY)
        if len(labels) > 1:
            if heat is not None:
                labels[1].configure(image=self.xray_pictures[1], text="", width=XRAY_DISPLAY, height=XRAY_DISPLAY)
            else:  # text-sized again: without an image, a Label's width and height count characters and lines
                labels[1].configure(image="", text=no_heat_text, wraplength=XRAY_DISPLAY - 16,
                                    width=XRAY_DISPLAY // 8, height=XRAY_DISPLAY // 16)

    def _render_xray(self, result: dict, source: Path, size) -> None:
        lines = [f"Image: {source.name}, read as {size[1]}x{size[0]} greyscale (the size of your X-ray training images)."]
        lines.append("Probabilities:")
        for name, p in result["probabilities"].items():
            lines.append(f"   • {name}: {p:.0%}")
        method = result["explanation"]["method"].rstrip(".")
        if result.get("heatmap_note"):
            lines.append(f"\n{result['heatmap_note']}. {method[:1].upper()}{method[1:]}.")
        else:
            lines.append(f"\nHeat map: {method}.")
            lines.append("Jet colours: red marks the regions that pushed the model most towards its answer, blue the "
                         "least; they are not an outline of a lesion.")
        if result.get("csv_path"):
            saved = [Path(result["csv_path"]).name] + ([Path(result["overlay_path"]).name] if result.get("overlay_path") else [])
            lines.append(f"Saved next to the image: {' and '.join(saved)}.")
        model = result["model"]
        lines.append(f"Model: {model.get('architecture')} v{model.get('version')} from {model.get('round_id')}.")
        lines.append(f"{model.get('batchnorm', '').rstrip('.')}.")
        if model.get("trained_on_simulated_data"):
            lines.append("This hospital's training data for this model was SIMULATED, so the result says nothing about "
                         "real patients.")
        lines.append(f"\n{result['disclaimer']}")
        finding = result["probabilities"][result["class_names"][1]] >= 0.5
        self._show(result["headline"], "\n".join(lines), RISK if finding else CALM)

    def score_xray_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Choose a folder of chest X-rays")
        if not chosen:
            return
        source = Path(chosen)
        target = source.parent / f"{source.name}_xray_predictions.csv"
        overlays = source.parent / f"{source.name}_xray_overlays"
        folder = self._xray_folder()
        self.score_button.configure(state="disabled")
        self._show("Classifying the X-rays…", "", None)

        def work():
            predictor = self.session.xray_predictor(folder)
            table, summary = predictor.score(source, overlay_dir=overlays)
            table.to_csv(target, index=False)
            return table, summary

        def done(result, error):
            self.score_button.configure(state="normal")
            if error:
                self._show("Cannot classify the folder", str(error), RISK)
                return
            from ml.prediction.xray import describe_summary

            table, summary = result
            lines = []
            for _, r in table[table["problem"] == ""].head(12).iterrows():
                lines.append(f"   • {r['file']}: {r['prediction']} ({float(r['confidence']):.0%})")
            for _, r in table[table["problem"] != ""].head(5).iterrows():
                lines.append(f"   • {r['file']}: not read. {r['problem']}")
            lines.append(f"\nAll results written to:\n{target}\nHeat-map overlays in:\n{overlays}")
            if summary["explained"] < summary["images"]:
                lines.append(f"Heat maps were made for the first {summary['explained']} images only.")
            if summary.get("without_heat_map"):
                lines.append(f"{summary['without_heat_map']} image(s) have no heat map because it was empty (the 'note' "
                             "column says so); no overlay is saved for them.")
            for method in summary["methods"]:
                lines.append(f"Heat map: {method.rstrip('.')}.")
            model = summary["model"]
            lines.append(f"Model: {model.get('architecture')} v{model.get('version')} from {model.get('round_id')}.")
            lines.append(f"{model.get('batchnorm', '').rstrip('.')}.")
            if model.get("trained_on_simulated_data"):
                lines.append("This hospital's training data for this model was SIMULATED.")
            lines.append(f"\n{summary['disclaimer']}")
            self._show(describe_summary(summary), "\n".join(lines), None)
            self.log(f"classified {summary['images']} X-ray(s) from {source.name} on this computer; nothing was sent")

        self.run_in_background(work, done)

    def clear(self) -> None:
        for variable in self.entries.values():
            variable.set("")
        for label in getattr(self, "xray_labels", []):
            if label.winfo_exists():
                label.configure(image="", text="", width=XRAY_DISPLAY // 8, height=XRAY_DISPLAY // 16)
        self.xray_pictures = []
        self._show("", "", None)

    def _show(self, headline: str, body: str, colour: Optional[str]) -> None:
        self.headline.configure(text=headline, fg=colour or "#1b2430")
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", body)
        self.details.configure(state="disabled")

    # ------------------------------------------------------------ predict
    def predict(self) -> None:
        modality = self.modality
        if modality is None:
            return
        if modality == "ecg":
            self.open_ecg()
            return
        if modality == "xray":
            self.open_xray()
            return
        values = {name: variable.get().strip() or None for name, variable in self.entries.items()}
        folder = self.data_dir()
        self.predict_button.configure(state="disabled")
        self._show("Predicting…", "", None)

        def work():
            return self.session.predictor(modality, Path(folder) if folder else None).predict_one(values)

        def done(result, error):
            self.predict_button.configure(state="normal")
            if error:
                self._show("Cannot predict", str(error), RISK)
                return
            self._render(result)
            self.log(f"prediction made on this computer ({LABELS.get(modality, modality)}); nothing was sent")

        self.run_in_background(work, done)

    def _render(self, result: dict) -> None:
        percent = round(100 * result["probability"])
        threshold = round(100 * result["threshold"])
        headline = f"{result['prediction']}: {percent}% (threshold {threshold}%)"
        lines = []
        raising = [f for f in result["factors"] if f["direction"] == "raises"][:3]
        lowering = [f for f in result["factors"] if f["direction"] == "lowers"][:3]
        def bullets(factors):
            return [
                f"   • {f['label']}: {format_value(f['value'], f['unit'])}" + (" (estimated)" if f.get("estimated") else "")
                for f in factors
            ]

        if raising:
            lines += ["Raised the risk most:"] + bullets(raising)
        if lowering:
            lines += ["Lowered the risk most:"] + bullets(lowering)
        estimated = [i for i in result["inputs"] if i["estimated"]]
        if estimated:
            lines.append(
                "\nEstimated from your training records (not entered): "
                + ", ".join(f"{i['label']} ≈ {format_value(i['value'], i['unit'])}" for i in estimated)
            )
        if result.get("explanation_method"):
            lines.append(f"\nHow the reasons were found: {result['explanation_method']}.")
        model = result["model"]
        lines.append(f"Model: {model.get('architecture')} v{model.get('version')} from {model.get('round_id')}.")
        lines.append(f"\n{result['disclaimer']}")
        self._show(headline, "\n".join(lines), RISK if result["positive"] else CALM)

    def score_file(self) -> None:
        modality = self.modality
        if modality is None:
            return
        if modality == "ecg":
            self.open_ecg()
            return
        if modality == "xray":
            self.score_xray_folder()
            return
        chosen = filedialog.askopenfilename(
            title="Choose a CSV of new patients", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not chosen:
            return
        folder = self.data_dir()
        source = Path(chosen)
        target = source.with_name(f"{source.stem}_predictions.csv")

        def work():
            import pandas as pd

            frame = pd.read_csv(source)
            scored = self.session.score_frame(modality, Path(folder) if folder else None, frame)
            scored.to_csv(target, index=False)
            return scored

        def done(scored, error):
            if error:
                messagebox.showerror("Score a CSV file", str(error), parent=self.top)
                return
            flagged = int(scored["probability"].ge(0.5).sum())
            problems = int((scored["problem"] != "").sum())
            text = f"{len(scored)} patient(s) scored; {flagged} at or above the threshold."
            if problems:
                text += f" {problems} row(s) could not be scored (see the 'problem' column)."
            self._show("File scored", f"{text}\n\nResults written to:\n{target}\n\n{DISCLAIMER}", None)
            self.log(f"scored {len(scored)} patient(s) from {source.name} on this computer; results in {target.name}")

        self._show("Scoring the file…", "", None)
        self.run_in_background(work, done)
