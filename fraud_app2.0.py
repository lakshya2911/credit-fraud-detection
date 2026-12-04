"""
Fraud Guard - Risk Intelligence Platform (credit card fraud detector).
Just press Run: a window opens.

One-time setup:  pip install customtkinter

- If fraud_model.joblib exists next to this file, it loads right away.
- Otherwise it learns from the CSV file (takes a few seconds) and saves
  fraud_model.joblib so the next launch is instant.
"""
import importlib
import importlib.util
import queue
import random
import subprocess
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

REQUIRED = {  # import name -> pip name
    "customtkinter": "customtkinter",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
}


def ensure_packages():
    """Install any missing packages automatically."""
    missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"Installing missing packages: {', '.join(missing)} ...")
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    try:
        subprocess.check_call(cmd)
    except Exception:  # noqa: BLE001
        try:
            subprocess.check_call(cmd + ["--break-system-packages"])
        except Exception:  # noqa: BLE001
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "Missing packages",
                "Automatic install failed. Open Terminal and run:\n\n"
                f"{sys.executable} -m pip install {' '.join(missing)}\n\n"
                "Then run the app again.",
            )
            sys.exit(1)
    importlib.invalidate_caches()


ensure_packages()
import customtkinter as ctk  # noqa: E402
import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DATA_PATH = Path("/Users/lakshya/Downloads/credit_card_fraud_detection/creditcardFraud.csv")
MODEL_PATH = Path(__file__).parent / "fraud_model.joblib"
TARGET = "class"
VISIBLE_INPUTS = ("Time", "Amount")
DISPLAY_LABELS = {
    "Time": "Time (s)",
    "Amount": "Amount (EUR)",  # currency has no SI unit; change if your CSV is not in EUR
}

# ---------- theme: corporate light with navy sidebar ----------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

BG = "#f1f4f9"
SIDEBAR = "#0a2540"
SIDEBAR_ALT = "#123a63"
SIDEBAR_TEXT = "#b7c5d8"
CARD = "#ffffff"
CARD_ALT = "#f6f8fb"
BORDER = "#dde3ec"
ACCENT = "#1b4fd8"
ACCENT_HOVER = "#153fb0"
ACCENT_SOFT = "#dbe6ff"
TEXT = "#0f1b2d"
MUTED = "#5f6f86"
GOOD = "#15803d"
GOOD_BG = "#ecfdf3"
GOOD_BORDER = "#9fdcb8"
BAD = "#b91c1c"
BAD_BG = "#fef2f2"
BAD_BORDER = "#f2b3b3"

# ---------- fonts (picked from what is installed) ----------
FONT = "Helvetica"
MONO = "Courier"


def pick_fonts():
    """Choose the best available professional typefaces."""
    global FONT, MONO
    installed = set(tkfont.families())
    for name in ("Avenir Next", "SF Pro Text", "Segoe UI", "Helvetica Neue",
                 "Calibri", "Arial"):
        if name in installed:
            FONT = name
            break
    for name in ("SF Mono", "Menlo", "Consolas", "Cascadia Mono", "Courier New"):
        if name in installed:
            MONO = name
            break


def f(size=13, bold=False, mono=False):
    return ctk.CTkFont(
        family=MONO if mono else FONT, size=size,
        weight="bold" if bold else "normal",
    )


# ---------------------------------------------------------------
# Model logic
# ---------------------------------------------------------------
def encode_target(y):
    """Convert yes/no (or true/false, fraud/legit) labels to 1/0."""
    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int)
    mapping = {
        "yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0,
        "fraud": 1, "legit": 0, "1": 1, "0": 0,
    }
    out = y.astype(str).str.strip().str.lower().map(mapping)
    if out.isna().any():
        raise ValueError(f"Unrecognised labels in '{TARGET}': {sorted(y.unique())}")
    return out.astype(int)


def train_and_save(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop(TARGET, axis=1)
    y = encode_target(df[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)[:, 1]

    legit_rows = X_test[y_test == 0].head(25).to_dict(orient="records")
    fraud_rows = X_test[y_test == 1].head(25).to_dict(orient="records")

    bundle = {
        "model": model,
        "scaler": scaler,
        "features": list(X.columns),
        "medians": X.median(),
        "samples": {"legit": legit_rows, "fraud": fraud_rows},
        "metrics": {
            "report": pd.DataFrame(
                classification_report(y_test, y_pred, output_dict=True)
            ).T,
            "cm": confusion_matrix(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
        },
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict_proba(art, frame):
    scaled = art["scaler"].transform(frame[art["features"]].values)
    return art["model"].predict_proba(scaled)[:, 1]


# ---------------------------------------------------------------
# Reusable widgets
# ---------------------------------------------------------------
class StatCard(ctk.CTkFrame):
    def __init__(self, master, title, value="-", subtitle="", color=TEXT):
        super().__init__(
            master, corner_radius=10, fg_color=CARD,
            border_width=1, border_color=BORDER,
        )
        ctk.CTkLabel(
            self, text=title.upper(), text_color=MUTED, font=f(11, True)
        ).pack(anchor="w", padx=18, pady=(16, 2))
        self.value_lbl = ctk.CTkLabel(
            self, text=value, text_color=color, font=f(28, True),
        )
        self.value_lbl.pack(anchor="w", padx=18)
        if subtitle:
            ctk.CTkLabel(
                self, text=subtitle, text_color=MUTED, font=f(11)
            ).pack(anchor="w", padx=18, pady=(2, 14))
        else:
            ctk.CTkFrame(self, height=14, fg_color="transparent").pack()

    def set(self, value, color=TEXT):
        self.value_lbl.configure(text=value, text_color=color)


def page_header(parent, title, subtitle=""):
    box = ctk.CTkFrame(parent, fg_color="transparent")
    ctk.CTkLabel(box, text=title, text_color=TEXT, font=f(26, True)).pack(anchor="w")
    if subtitle:
        ctk.CTkLabel(
            box, text=subtitle, text_color=MUTED, font=f(13)
        ).pack(anchor="w", pady=(3, 0))
    ctk.CTkFrame(box, height=2, width=44, fg_color=ACCENT, corner_radius=1).pack(
        anchor="w", pady=(10, 0)
    )
    return box


# ---------------------------------------------------------------
# App
# ---------------------------------------------------------------
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        pick_fonts()
        self.title("Fraud Guard | Risk Intelligence Platform")
        self.geometry("1180x760")
        self.minsize(980, 640)

        self.art = None
        self.batch_df = None
        self.last_single_p = None
        self.hidden_features = []
        self.hidden_values = {}
        self.q = queue.Queue()
        self.csv_path = DATA_PATH

        # loading card
        self.loading = ctk.CTkFrame(
            self, fg_color=CARD, corner_radius=12,
            border_width=1, border_color=BORDER,
        )
        self.loading.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(
            self.loading, text="FRAUD GUARD", text_color=SIDEBAR,
            font=f(26, True),
        ).pack(padx=56, pady=(34, 2))
        ctk.CTkLabel(
            self.loading, text="Risk Intelligence Platform", text_color=MUTED,
            font=f(12),
        ).pack(padx=56, pady=(0, 14))
        self.status = ctk.CTkLabel(
            self.loading, text="Initialising secure environment...",
            text_color=MUTED, font=f(13),
        )
        self.status.pack(padx=56, pady=(0, 16))
        self.pb = ctk.CTkProgressBar(
            self.loading, mode="indeterminate", width=300,
            height=6, fg_color=BORDER, progress_color=ACCENT,
        )
        self.pb.pack(padx=56, pady=(0, 34))
        self.pb.start()
        self.after(100, self.start_loading)

    # ---------- loading ----------
    def start_loading(self):
        if not MODEL_PATH.exists() and not self.csv_path.exists():
            messagebox.showinfo(
                "Select data file",
                "The data file could not be found automatically.\n"
                "Please select creditcardFraud.csv.",
            )
            chosen = filedialog.askopenfilename(
                title="Select creditcardFraud.csv", filetypes=[("CSV", "*.csv")]
            )
            if not chosen:
                self.destroy()
                return
            self.csv_path = Path(chosen)

        if MODEL_PATH.exists():
            self.status.configure(text="Loading saved fraud model...")
        else:
            self.status.configure(text="Training model on your data (a few seconds)...")

        threading.Thread(target=self._load_worker, daemon=True).start()
        self.after(200, self._poll)

    def _load_worker(self):
        try:
            if MODEL_PATH.exists():
                art = joblib.load(MODEL_PATH)
                if "samples" not in art and self.csv_path.exists():
                    art = train_and_save(self.csv_path)
            else:
                art = train_and_save(self.csv_path)
            self.q.put(("ok", art))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", str(e)))

    def _poll(self):
        try:
            kind, payload = self.q.get_nowait()
        except queue.Empty:
            self.after(200, self._poll)
            return
        if kind == "error":
            messagebox.showerror("Something went wrong", payload)
            self.destroy()
            return
        self.art = payload
        self.pb.stop()
        self.loading.destroy()
        self.build_ui()

    # ---------- shell: sidebar + pages ----------
    def build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # sidebar
        side = ctk.CTkFrame(self, width=260, corner_radius=0, fg_color=SIDEBAR)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)

        # brand header
        brand = ctk.CTkFrame(side, fg_color="transparent")
        brand.pack(fill="x", padx=22, pady=(28, 8))

        icon = ctk.CTkFrame(brand, width=40, height=40, corner_radius=8, fg_color=ACCENT)
        icon.pack(side="left")
        icon.pack_propagate(False)
        ctk.CTkLabel(icon, text="FG", text_color="white", font=f(14, True)).pack(expand=True)

        title_box = ctk.CTkFrame(brand, fg_color="transparent")
        title_box.pack(side="left", padx=(12, 0))
        ctk.CTkLabel(
            title_box, text="Fraud Guard", text_color="white", font=f(18, True),
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_box, text="Risk Intelligence", text_color=SIDEBAR_TEXT, font=f(12),
        ).pack(anchor="w")

        ctk.CTkFrame(side, height=1, fg_color=SIDEBAR_ALT, corner_radius=0).pack(
            fill="x", padx=22, pady=(18, 14)
        )
        ctk.CTkLabel(
            side, text="WORKSPACE", text_color=SIDEBAR_TEXT, font=f(10, True),
        ).pack(anchor="w", padx=24, pady=(0, 6))

        # navigation
        self.nav_buttons = {}
        for key, label in (
            ("single", "Single Transaction"),
            ("batch", "Batch Screening"),
            ("perf", "Model Performance"),
        ):
            b = ctk.CTkButton(
                side, text=label, anchor="w", height=42, corner_radius=6,
                fg_color="transparent", hover_color=SIDEBAR_ALT,
                text_color=SIDEBAR_TEXT, font=f(14),
                command=lambda k=key: self.show_page(k),
            )
            b.pack(fill="x", padx=14, pady=2)
            self.nav_buttons[key] = b

        # alert level card
        thr = ctk.CTkFrame(
            side, fg_color=SIDEBAR_ALT, corner_radius=10,
        )
        thr.pack(side="bottom", fill="x", padx=14, pady=18)
        row = ctk.CTkFrame(thr, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(14, 0))
        ctk.CTkLabel(
            row, text="Alert threshold", text_color="white", font=f(13, True),
        ).pack(side="left")
        self.thr_value = ctk.CTkLabel(
            row, text=" 50% ", text_color="white", fg_color=ACCENT,
            corner_radius=5, font=f(12, True),
        )
        self.thr_value.pack(side="right")

        self.threshold = 0.50
        self.slider = ctk.CTkSlider(
            thr, from_=0.05, to=0.95, number_of_steps=18,
            command=self._on_threshold, fg_color=SIDEBAR,
            progress_color=ACCENT, button_color="white", button_hover_color=ACCENT_SOFT,
        )
        self.slider.set(0.50)
        self.slider.pack(fill="x", padx=14, pady=(12, 8))
        ctk.CTkLabel(
            thr,
            text="Lower: catches more fraud\nHigher: fewer false alarms",
            text_color=SIDEBAR_TEXT, font=f(11), justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 14))

        # content area
        content = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        content.grid(row=0, column=1, sticky="nsew")
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)

        self.pages = {}
        for key in ("single", "batch", "perf"):
            fr = ctk.CTkFrame(content, fg_color="transparent")
            fr.grid(row=0, column=0, sticky="nsew", padx=36, pady=30)
            self.pages[key] = fr

        self.build_single(self.pages["single"])
        self.build_batch(self.pages["batch"])
        self.build_perf(self.pages["perf"])
        self.show_page("single")

    def show_page(self, name):
        for k, b in self.nav_buttons.items():
            active = k == name
            b.configure(
                fg_color=ACCENT if active else "transparent",
                text_color="white" if active else SIDEBAR_TEXT,
            )
        self.pages[name].tkraise()

    def _on_threshold(self, value):
        self.threshold = round(float(value) / 0.05) * 0.05
        self.thr_value.configure(text=f" {self.threshold:.0%} ")
        if self.last_single_p is not None:
            self.show_single_result(self.last_single_p)
        if self.batch_df is not None:
            self.refresh_batch()

    # ---------- single transaction ----------
    def build_single(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        page_header(
            page, "Single Transaction",
            "Assess the fraud risk of an individual payment.",
        ).grid(row=0, column=0, sticky="w", pady=(0, 20))

        visible = [x for x in VISIBLE_INPUTS if x in self.art["features"]]
        if not visible:
            visible = [
                x for x in self.art["features"]
                if not (x.startswith("V") and x[1:].isdigit())
            ]

        self.hidden_features = [x for x in self.art["features"] if x not in visible]
        self.hidden_values = {
            x: float(self.art["medians"][x]) for x in self.hidden_features
        }

        inputs_card = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER,
        )
        inputs_card.grid(row=1, column=0, sticky="ew")
        cols_count = max(len(visible), 1)
        for c in range(cols_count):
            inputs_card.grid_columnconfigure(c, weight=1)

        self.entries = {}
        for c, name in enumerate(visible):
            cell = ctk.CTkFrame(inputs_card, fg_color="transparent")
            cell.grid(row=0, column=c, sticky="ew", padx=22, pady=(22, 16))
            ctk.CTkLabel(
                cell, text=DISPLAY_LABELS.get(name, name).upper(),
                text_color=MUTED, font=f(11, True),
            ).pack(anchor="w")
            e = ctk.CTkEntry(
                cell, height=44, corner_radius=6, fg_color=CARD_ALT,
                border_width=1, border_color=BORDER, text_color=TEXT,
                font=f(15),
            )
            e.insert(0, f"{float(self.art['medians'][name]):.4f}")
            e.bind("<FocusIn>", lambda _ev, entry=e: entry.configure(border_color=ACCENT))
            e.bind("<FocusOut>", lambda _ev, entry=e: entry.configure(border_color=BORDER))
            e.bind("<Return>", lambda _ev: self.check_single())
            e.pack(fill="x", pady=(6, 0))
            self.entries[name] = e

        # hidden V1-V28 sample bar
        ctx_bar = ctk.CTkFrame(inputs_card, fg_color=CARD_ALT, corner_radius=6)
        ctx_bar.grid(
            row=1, column=0, columnspan=cols_count,
            sticky="ew", padx=22, pady=(4, 22),
        )
        ctx_bar.grid_columnconfigure(0, weight=1)

        self.ctx_label = ctk.CTkLabel(
            ctx_bar,
            text="Additional card attributes: baseline (average) values",
            text_color=MUTED, font=f(12),
        )
        self.ctx_label.grid(row=0, column=0, sticky="w", padx=14, pady=12)

        samples = self.art.get("samples", {})
        if samples.get("legit") or samples.get("fraud"):
            sample_btns = ctk.CTkFrame(ctx_bar, fg_color="transparent")
            sample_btns.grid(row=0, column=1, padx=10, pady=8)
            if samples.get("legit"):
                ctk.CTkButton(
                    sample_btns, text="Load legitimate sample", height=32, corner_radius=6,
                    fg_color=GOOD_BG, hover_color="#d3f5e1",
                    border_width=1, border_color=GOOD_BORDER, text_color=GOOD,
                    font=f(12, True),
                    command=lambda: self.load_sample("legit"),
                ).pack(side="left", padx=(0, 8))
            if samples.get("fraud"):
                ctk.CTkButton(
                    sample_btns, text="Load fraudulent sample", height=32, corner_radius=6,
                    fg_color=BAD_BG, hover_color="#fbdcdc",
                    border_width=1, border_color=BAD_BORDER, text_color=BAD,
                    font=f(12, True),
                    command=lambda: self.load_sample("fraud"),
                ).pack(side="left")

        # spacer
        ctk.CTkFrame(page, fg_color="transparent").grid(row=2, column=0, sticky="nsew")

        # result card
        self.bottom = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER,
        )
        self.bottom.grid(row=3, column=0, sticky="ew", pady=(16, 0))
        self.bottom.grid_columnconfigure(1, weight=1)

        btns = ctk.CTkFrame(self.bottom, fg_color="transparent")
        btns.grid(row=0, column=0, padx=22, pady=22)
        ctk.CTkButton(
            btns, text="Run assessment", height=46, width=185, corner_radius=6,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="white",
            font=f(15, True),
            command=self.check_single,
        ).pack()
        ctk.CTkButton(
            btns, text="Reset", height=32, width=185, corner_radius=6,
            fg_color="transparent", hover_color=CARD_ALT, text_color=MUTED,
            font=f(13),
            command=self.reset_single,
        ).pack(pady=(8, 0))

        res = ctk.CTkFrame(self.bottom, fg_color="transparent")
        res.grid(row=0, column=1, sticky="ew", padx=(8, 26), pady=22)
        res.grid_columnconfigure(0, weight=1)

        top_res = ctk.CTkFrame(res, fg_color="transparent")
        top_res.grid(row=0, column=0, sticky="ew")
        top_res.grid_columnconfigure(0, weight=1)

        self.res_title = ctk.CTkLabel(
            top_res, text="Awaiting assessment", text_color=TEXT, font=f(22, True),
        )
        self.res_title.grid(row=0, column=0, sticky="w")

        self.res_pct = ctk.CTkLabel(
            top_res, text="", text_color=MUTED, font=f(22, True),
        )
        self.res_pct.grid(row=0, column=1, sticky="e")

        self.res_sub = ctk.CTkLabel(
            res, text="Enter Time and Amount above, then select Run assessment.",
            text_color=MUTED, font=f(13),
        )
        self.res_sub.grid(row=1, column=0, sticky="w", pady=(4, 12))

        self.res_bar = ctk.CTkProgressBar(
            res, height=10, corner_radius=5,
            fg_color=BORDER, progress_color=ACCENT,
        )
        self.res_bar.set(0)
        self.res_bar.grid(row=2, column=0, sticky="ew")

    def load_sample(self, kind):
        pool = self.art.get("samples", {}).get(kind, [])
        if not pool:
            return
        row = random.choice(pool)
        for name in self.hidden_features:
            self.hidden_values[name] = float(row[name])
        for name, e in self.entries.items():
            e.delete(0, "end")
            e.insert(0, f"{float(row[name]):.4f}")
        word = "legitimate" if kind == "legit" else "fraudulent"
        self.ctx_label.configure(
            text=f"Additional card attributes: real {word} sample loaded"
        )

    def reset_single(self):
        for name in self.hidden_features:
            self.hidden_values[name] = float(self.art["medians"][name])
        for name, e in self.entries.items():
            e.delete(0, "end")
            e.insert(0, f"{float(self.art['medians'][name]):.4f}")
        self.ctx_label.configure(
            text="Additional card attributes: baseline (average) values"
        )
        self.last_single_p = None
        self.bottom.configure(fg_color=CARD, border_color=BORDER)
        self.res_title.configure(text="Awaiting assessment", text_color=TEXT)
        self.res_pct.configure(text="")
        self.res_sub.configure(
            text="Enter Time and Amount above, then select Run assessment."
        )
        self.res_bar.configure(progress_color=ACCENT)
        self.res_bar.set(0)

    def check_single(self):
        try:
            row = dict(self.hidden_values)
            for name, e in self.entries.items():
                row[name] = float(e.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numeric values only.")
            return
        self.last_single_p = float(predict_proba(self.art, pd.DataFrame([row]))[0])
        self.show_single_result(self.last_single_p)

    def show_single_result(self, p):
        fraud = p >= self.threshold
        color = BAD if fraud else GOOD
        self.bottom.configure(
            fg_color=BAD_BG if fraud else GOOD_BG,
            border_color=BAD_BORDER if fraud else GOOD_BORDER,
        )
        self.res_title.configure(
            text="High risk: potential fraud" if fraud else "Low risk: transaction cleared",
            text_color=color,
        )
        self.res_pct.configure(text=f"{p:.1%}", text_color=color)
        self.res_sub.configure(
            text=(
                f"Fraud probability is {p:.1%}, above the {self.threshold:.0%} alert threshold."
                if fraud
                else f"Fraud probability is {p:.1%}, below the {self.threshold:.0%} alert threshold."
            )
        )
        self.res_bar.configure(progress_color=color)
        self.res_bar.set(min(max(p, 0.0), 1.0))

    # ---------- batch ----------
    def build_batch(self, page):
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)

        page_header(
            page, "Batch Screening",
            "Upload a file of transactions to assess every row at once.",
        ).grid(row=0, column=0, sticky="w", pady=(0, 16))

        bar = ctk.CTkFrame(page, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        bar.grid_columnconfigure(2, weight=1)

        ctk.CTkButton(
            bar, text="Open CSV...", height=40, width=140, corner_radius=6,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="white",
            font=f(14, True),
            command=self.load_batch,
        ).grid(row=0, column=0)

        self.save_btn = ctk.CTkButton(
            bar, text="Export results...", height=40, width=150, corner_radius=6,
            fg_color=CARD, hover_color=BORDER, text_color=TEXT,
            border_width=1, border_color=BORDER, font=f(14),
            state="disabled", command=self.save_batch,
        )
        self.save_btn.grid(row=0, column=1, padx=10)

        self.file_lbl = ctk.CTkLabel(
            bar, text="No file selected", text_color=MUTED, font=f(12)
        )
        self.file_lbl.grid(row=0, column=2, sticky="e")

        stats = ctk.CTkFrame(page, fg_color="transparent")
        stats.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        for c in range(3):
            stats.grid_columnconfigure(c, weight=1, uniform="s")
        self.stat_rows = StatCard(stats, "Transactions screened")
        self.stat_flag = StatCard(stats, "Flagged as fraud")
        self.stat_rate = StatCard(stats, "Fraud rate")
        for c, w in enumerate((self.stat_rows, self.stat_flag, self.stat_rate)):
            w.grid(row=0, column=c, sticky="ew", padx=(0 if c == 0 else 10, 0))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview", background=CARD, fieldbackground=CARD,
            foreground=TEXT, rowheight=34, borderwidth=0,
            font=(FONT, 12),
        )
        style.configure(
            "Treeview.Heading", background="#eaeff6", foreground=TEXT,
            relief="flat", font=(FONT, 12, "bold"), padding=9,
        )
        style.map("Treeview", background=[("selected", ACCENT_SOFT)],
                  foreground=[("selected", TEXT)])
        style.map("Treeview.Heading", background=[("active", "#dde5f0")])

        wrap = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER,
        )
        wrap.grid(row=3, column=0, sticky="nsew")
        wrap.grid_columnconfigure(0, weight=1)
        wrap.grid_rowconfigure(0, weight=1)

        cols = ("row", "risk", "result")
        self.tree = ttk.Treeview(wrap, columns=cols, show="headings")
        for c, title, w in zip(cols, ("Row #", "Fraud risk", "Status"), (120, 200, 180)):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, anchor="center")
        self.tree.tag_configure("fraud", foreground=BAD, background=BAD_BG)
        self.tree.tag_configure("legit", foreground=TEXT, background=CARD)

        sb = ctk.CTkScrollbar(wrap, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=10)
        sb.grid(row=0, column=1, sticky="ns", padx=(4, 10), pady=10)

        ctk.CTkLabel(
            page, text="Showing the 500 highest-risk transactions.",
            text_color=MUTED, font=f(11),
        ).grid(row=4, column=0, sticky="w", pady=(6, 0))

    def load_batch(self):
        path = filedialog.askopenfilename(title="Select CSV", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not open file", str(e))
            return
        missing = [x for x in self.art["features"] if x not in df.columns]
        if missing:
            messagebox.showerror("Missing columns in CSV", ", ".join(missing))
            return
        df["fraud_probability"] = predict_proba(self.art, df)
        self.batch_df = df
        self.file_lbl.configure(text=f"File: {Path(path).name}")
        self.save_btn.configure(state="normal")
        self.refresh_batch()

    def refresh_batch(self):
        df = self.batch_df
        df["prediction"] = (df["fraud_probability"] >= self.threshold).map(
            {True: "Fraud", False: "Safe"}
        )
        n_fraud = int((df["prediction"] == "Fraud").sum())
        self.stat_rows.set(f"{len(df):,}")
        self.stat_flag.set(f"{n_fraud:,}", BAD if n_fraud else GOOD)
        self.stat_rate.set(f"{n_fraud / len(df):.2%}")

        self.tree.delete(*self.tree.get_children())
        top = df.sort_values("fraud_probability", ascending=False).head(500)
        for idx, r in top.iterrows():
            tag = "fraud" if r["prediction"] == "Fraud" else "legit"
            self.tree.insert(
                "", "end", tags=(tag,),
                values=(idx, f"{r['fraud_probability']:.1%}", r["prediction"]),
            )

    def save_batch(self):
        if self.batch_df is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="fraud_predictions.csv"
        )
        if path:
            self.batch_df.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Results saved to\n{path}")

    # ---------- performance ----------
    def build_perf(self, page):
        m = self.art["metrics"]
        cm = m["cm"]
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)

        page_header(
            page, "Model Performance",
            "Evaluated on 20% of the data held out during training (50% threshold).",
        ).grid(row=0, column=0, sticky="w", pady=(0, 16))

        try:
            fr = m["report"].loc["1"]
            prec, rec = f"{fr['precision']:.1%}", f"{fr['recall']:.1%}"
        except KeyError:
            prec = rec = "-"

        stats = ctk.CTkFrame(page, fg_color="transparent")
        stats.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        cards = [
            StatCard(stats, "Overall score", f"{m['roc_auc']:.1%}", "ROC-AUC", ACCENT),
            StatCard(stats, "Fraud focus score", f"{m['pr_auc']:.1%}", "PR-AUC", ACCENT),
            StatCard(stats, "Precision", prec, "Correct when flagging fraud", TEXT),
            StatCard(stats, "Recall", rec, "Share of real fraud caught", GOOD),
        ]
        for c, w in enumerate(cards):
            stats.grid_columnconfigure(c, weight=1, uniform="p")
            w.grid(row=0, column=c, sticky="ew", padx=(0 if c == 0 else 10, 0))

        cmf = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER,
        )
        cmf.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        ctk.CTkLabel(
            cmf, text="Test results breakdown", text_color=TEXT, font=f(15, True),
        ).grid(row=0, column=0, sticky="w", padx=20, pady=(14, 8))

        grid = ctk.CTkFrame(cmf, fg_color="transparent")
        grid.grid(row=1, column=0, sticky="w", padx=20, pady=(0, 18))
        for j, t in enumerate(("Predicted: Safe", "Predicted: Fraud"), start=1):
            ctk.CTkLabel(grid, text=t, text_color=MUTED, font=f(12, True)).grid(
                row=0, column=j, padx=6, pady=(0, 4)
            )
        for i, t in enumerate(("Actual: Safe", "Actual: Fraud"), start=1):
            ctk.CTkLabel(grid, text=t, text_color=MUTED, font=f(12, True)).grid(
                row=i, column=0, padx=(0, 12), sticky="e"
            )

        tiles = [
            (cm[0][0], "Correctly cleared", GOOD_BG, GOOD_BORDER, GOOD),
            (cm[0][1], "False alarm", BAD_BG, BAD_BORDER, BAD),
            (cm[1][0], "Missed fraud", BAD_BG, BAD_BORDER, BAD),
            (cm[1][1], "Fraud caught", GOOD_BG, GOOD_BORDER, GOOD),
        ]
        for k, (val, caption, bg_col, bd_col, cap_col) in enumerate(tiles):
            tile = ctk.CTkFrame(
                grid, fg_color=bg_col, corner_radius=8,
                border_width=1, border_color=bd_col, width=178, height=72,
            )
            tile.grid(row=k // 2 + 1, column=k % 2 + 1, padx=6, pady=6)
            tile.pack_propagate(False)
            ctk.CTkLabel(
                tile, text=f"{int(val):,}", text_color=TEXT, font=f(20, True),
            ).pack(pady=(10, 0))
            ctk.CTkLabel(tile, text=caption, text_color=cap_col, font=f(11, True)).pack()

        box = ctk.CTkTextbox(
            page, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER, text_color=TEXT,
            font=f(12, mono=True),
        )
        box.grid(row=3, column=0, sticky="nsew")
        box.insert(
            "1.0",
            "Detailed metrics  (0 = safe, 1 = fraud)\n\n"
            + m["report"].round(3).to_string(),
        )
        box.configure(state="disabled")


if __name__ == "__main__":
    App().mainloop()
