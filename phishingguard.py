"""PhishingGuard AI: local, lexical phishing URL detection. Never visits a URL."""
import csv, json, queue, re, sqlite3, threading
from contextlib import closing
from datetime import datetime
from ipaddress import ip_address
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from urllib.parse import urlsplit, urlunsplit, parse_qsl
from xml.sax.saxutils import escape

import customtkinter as ctk
import joblib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DB, MODEL = ROOT / "history.db", ROOT / "model.joblib"
BG, WHITE, GREEN, DARK, LIGHT = "#F7FAF8", "#FFFFFF", "#16A36A", "#087443", "#E5F7ED"
TEXT, MUTED, WARN, DANGER = "#172B22", "#718078", "#F59E0B", "#EF4444"
COLORS = {"Legitimate": GREEN, "Suspicious": WARN, "Phishing": DANGER}
KEYWORDS = ("login", "verify", "secure", "account", "update", "bank", "confirm",
            "password", "signin", "paypal", "wallet", "free")
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly", "cutt.ly"}


# ---------- URL handling (shared by training and prediction) ----------
def parse(url):
    url = str(url).strip()
    if not url or len(url) > 2048 or any(c.isspace() for c in url):
        raise ValueError("Enter one URL without spaces (2048 characters at most).")
    if "://" not in url:
        url = "http://" + url
    p = urlsplit(url)
    host = p.hostname or ""
    if p.scheme not in ("http", "https") or ("." not in host and ":" not in host):
        raise ValueError("Enter a valid http or https website address.")
    p.port  # raises ValueError for an invalid port
    return url, p, host


def is_ip(host):
    try:
        ip_address(host)
        return True
    except ValueError:
        return False


def features(url):
    url, p, host = parse(url)
    ip = is_ip(host)
    return {
        "url_length": len(url), "host_length": len(host),
        "dots": url.count("."), "hyphens": url.count("-"),
        "underscores": url.count("_"), "slashes": p.path.count("/"),
        "special_chars": sum(url.count(c) for c in "?=&%!$*~"),
        "subdomains": 0 if ip else max(host.count(".") - 1, 0),
        "ip_address": int(ip), "https": int(p.scheme == "https"),
        "keywords": sum(k in url.lower() for k in KEYWORDS),
        "shortener": int(host in SHORTENERS), "at_symbol": int("@" in p.netloc),
        "unusual_port": int(p.port not in (None, 80, 443)),
        "punycode": int("xn--" in host), "host_hyphens": host.count("-"),
        "query_params": len(parse_qsl(p.query, keep_blank_values=True)),
        "fragment": int(bool(p.fragment)), "digits": sum(c.isdigit() for c in url),
        "host_digits": sum(c.isdigit() for c in host),
    }


def redact(url):
    """Drop credentials, query values and fragment before anything is stored."""
    _, p, host = parse(url)
    netloc = p.netloc.rsplit("@", 1)[-1]
    query = "&".join(f"{k}=***" for k, _ in parse_qsl(p.query, keep_blank_values=True))
    return urlunsplit((p.scheme, netloc, p.path, query, ""))


def indicators(f):
    rules = [(f["ip_address"], "IP address used as host"),
             (f["at_symbol"], "@ symbol in address"),
             (f["shortener"], "URL shortening service"),
             (f["unusual_port"], "Unusual port"),
             (f["punycode"], "Punycode (look-alike) hostname"),
             (f["keywords"], "Sensitive keywords"),
             (f["subdomains"] > 2, "Many subdomains"),
             (f["host_hyphens"] > 2, "Many hyphens in hostname"),
             (f["url_length"] > 90, "Very long URL"),
             (not f["https"], "No HTTPS")]
    return [text for hit, text in rules if hit]


# ---------- Machine learning ----------
def train(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    label = "label" if "label" in df else "type"
    if "url" not in df or label not in df:
        raise ValueError("CSV needs a 'url' column and a 'label' or 'type' column.")
    names = {"legitimate": "Legitimate", "benign": "Legitimate", "good": "Legitimate",
             "phishing": "Phishing", "bad": "Phishing", "suspicious": "Suspicious"}
    df["y"] = df[label].astype(str).str.strip().str.lower().map(names)
    df = df.dropna(subset=["url", "y"]).drop_duplicates("url")
    if len(df) > 60000:
        df = df.sample(60000, random_state=42)
    rows, y, hosts = [], [], []
    for url, target in zip(df["url"], df["y"]):
        try:
            rows.append(features(url))
            hosts.append(parse(url)[2])
            y.append(target)
        except ValueError:
            continue
    classes = sorted(set(y))
    if len(rows) < 200 or not {"Legitimate", "Phishing"} <= set(classes):
        raise ValueError("Need 200+ valid rows with legitimate and phishing text labels.")
    X = pd.DataFrame(rows)
    y = pd.Series([classes.index(v) for v in y])
    # Split by hostname so one site never appears in both train and test.
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, hosts))
    groups = [hosts[i] for i in tr]
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=16, random_state=42),
        "Random Forest": RandomForestClassifier(150, n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(n_estimators=250, max_depth=7, learning_rate=0.1),
    }
    cv = StratifiedGroupKFold(3)
    scores = {n: cross_val_score(m, X.iloc[tr], y.iloc[tr], groups=groups, cv=cv,
                                 scoring="f1_macro").mean() for n, m in models.items()}
    best = max(scores, key=scores.get)
    model = models[best].fit(X.iloc[tr], y.iloc[tr])
    true, pred = y.iloc[te], model.predict(X.iloc[te])
    ids = range(len(classes))
    report = (
        f"Best model: {best}\nRows used: {len(X)} (test: {len(te)})\n"
        f"Accuracy: {accuracy_score(true, pred):.4f}\n"
        f"Macro F1: {f1_score(true, pred, average='macro'):.4f}\n"
        f"Weighted F1: {f1_score(true, pred, average='weighted'):.4f}\n\n"
        + classification_report(true, pred, labels=ids, target_names=classes)
        + f"\nConfusion matrix {classes}:\n{confusion_matrix(true, pred, labels=ids)}"
        + "\n\nCross-validation macro F1:\n"
        + "\n".join(f"  {n}: {s:.4f}" for n, s in scores.items()))
    joblib.dump({"model": model, "classes": classes, "columns": list(X),
                 "report": report}, MODEL)
    return report


def scan(url):
    if not MODEL.exists():
        raise ValueError("No trained model. Open Model and train with a dataset CSV.")
    bundle = joblib.load(MODEL) if not scan.cache else scan.cache
    scan.cache = bundle
    f = features(url)
    probs = bundle["model"].predict_proba(pd.DataFrame([f])[bundle["columns"]])[0]
    p = dict(zip(bundle["classes"], map(float, probs)))
    if "Suspicious" in p:
        verdict = max(p, key=p.get)
        confidence = p[verdict]
    else:  # two-class data: the uncertain probability band is Suspicious
        risk = p["Phishing"]
        verdict = ("Phishing" if risk >= 0.7 else
                   "Suspicious" if risk >= 0.35 else "Legitimate")
        confidence = max(risk, 1 - risk)
    result = {"url": redact(url), "verdict": verdict, "confidence": confidence * 100,
              "time": datetime.now().isoformat(sep=" ", timespec="seconds"),
              "indicators": indicators(f), "features": f}
    sql("INSERT INTO scans(url,verdict,confidence,time,details) VALUES(?,?,?,?,?)",
        (result["url"], verdict, result["confidence"], result["time"],
         json.dumps({"indicators": result["indicators"], "features": f})))
    return result


scan.cache = None


# ---------- Storage and exports ----------
def sql(query, args=()):
    with closing(sqlite3.connect(DB, timeout=10)) as db, db:
        return db.execute(query, args).fetchall()


def safe_cell(v):
    v = str(v)
    return "'" + v if v.startswith(("=", "+", "-", "@", "\t", "\r")) else v


def advice(verdict):
    return {"Legitimate": "No strong warning signs. Still check the address carefully.",
            "Suspicious": "Verify through an official channel before entering any data.",
            "Phishing": "Do not open it or enter data. Report it to your IT team."}[verdict]


# ---------- Interface ----------
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("PhishingGuard")
        self.geometry("1600x890")
        self.minsize(900, 600)
        self.jobs, self.busy, self.last = queue.Queue(), False, None
        sql("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY,url TEXT,"
            "verdict TEXT,confidence REAL,time TEXT,details TEXT)")
        side = ctk.CTkFrame(self, width=210, fg_color=WHITE, corner_radius=0)
        side.pack(side="left", fill="y")
        self.label(side, "🛡 ZaBir HaSan", 18, DARK).pack(padx=18, pady=(24, 4))
        self.label(side, "Detect Threats. Protect\nYour Digital World.", 11,
                   MUTED).pack(pady=(0, 20))
        self.status = self.label(self, "Ready", 11, MUTED)
        self.status.pack(side="bottom", anchor="w", padx=24, pady=6)
        main = ctk.CTkFrame(self, fg_color=BG)
        main.pack(fill="both", expand=True, padx=24, pady=(18, 0))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)
        self.pages = {}
        for name, build in [("Dashboard", self.dashboard), ("URL Scanner", self.scanner),
                            ("Scan History", self.history), ("Model", self.model_page)]:
            page = ctk.CTkFrame(main, fg_color=BG)
            page.grid(row=0, column=0, sticky="nsew")
            self.label(page, name, 26).pack(anchor="w", pady=(0, 12))
            build(page)
            self.pages[name] = page
            self.button(side, name, lambda n=name: self.show(n)).pack(fill="x", padx=14, pady=4)
        self.show("Dashboard")
        self.after(100, self.poll)

    def label(self, parent, text, size=13, color=TEXT, **kw):
        return ctk.CTkLabel(parent, text=text, text_color=color,
                            font=("Segoe UI", size, "bold" if size > 15 else "normal"), **kw)

    def button(self, parent, text, command):
        return ctk.CTkButton(parent, text=text, command=command, fg_color=GREEN,
                             hover_color=DARK, corner_radius=10, height=36)

    def show(self, name):
        self.pages[name].tkraise()
        self.refresh()

    # Workers never touch widgets; results come back through the queue.
    def run(self, work, done):
        if self.busy:
            return messagebox.showinfo("Please wait", "Another task is still running.")
        self.busy = True
        self.status.configure(text="Working…")
        self.bar.start()

        def worker():
            try:
                self.jobs.put((done, work(), None))
            except Exception as e:
                self.jobs.put((done, None, e))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        while not self.jobs.empty():
            done, value, error = self.jobs.get()
            self.busy = False
            self.bar.stop()
            self.status.configure(text="Ready")
            if error:
                messagebox.showerror("PhishingGuard AI", str(error))
            else:
                done(value)
        self.after(100, self.poll)

    def dashboard(self, page):
        row = ctk.CTkFrame(page, fg_color=BG)
        row.pack(fill="x")
        self.kpi = {}
        for i, name in enumerate(["Total scanned", "Legitimate", "Phishing",
                                  "Suspicious", "Detection rate"]):
            card = ctk.CTkFrame(row, fg_color=WHITE, corner_radius=14)
            card.grid(row=0, column=i, padx=5, sticky="ew")
            row.grid_columnconfigure(i, weight=1)
            self.label(card, name, 12, MUTED).pack(pady=(12, 0))
            self.kpi[name] = self.label(card, "0", 26, COLORS.get(name, DARK))
            self.kpi[name].pack(pady=(0, 12))
        self.figure = Figure(figsize=(8, 3.8), facecolor=BG)
        self.canvas = FigureCanvasTkAgg(self.figure, page)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=12)

    def scanner(self, page):
        self.entry = ctk.CTkEntry(page, placeholder_text="https://example.com", height=42)
        self.entry.pack(fill="x")
        self.entry.bind("<Return>", lambda e: self.do_scan())
        row = ctk.CTkFrame(page, fg_color=BG)
        row.pack(anchor="w", pady=10)
        for text, cmd in [("Scan URL", self.do_scan), ("Clear", self.clear),
                          ("Batch scan CSV", self.batch), ("Save PDF report", self.pdf)]:
            self.button(row, text, cmd).pack(side="left", padx=(0, 8))
        self.bar = ctk.CTkProgressBar(page, mode="indeterminate", progress_color=GREEN)
        self.bar.pack(fill="x")
        self.verdict = self.label(page, "Enter a URL to check it", 22, MUTED)
        self.verdict.pack(anchor="w", pady=10)
        self.output = ctk.CTkTextbox(page, fg_color=WHITE, text_color=TEXT,
                                     font=("Consolas", 13))
        self.output.pack(fill="both", expand=True)

    def write(self, box, text):
        box.delete("1.0", "end")
        box.insert("1.0", text)

    def do_scan(self):
        url = self.entry.get()
        self.run(lambda: scan(url), self.show_result)

    def show_result(self, r):
        self.last = r
        self.verdict.configure(text=f"{r['verdict']}  ({r['confidence']:.1f}% confidence)",
                               text_color=COLORS[r["verdict"]])
        self.write(self.output, self.describe(r))

    def describe(self, r):
        signs = ", ".join(r["indicators"]) or "None"
        table = "\n".join(f"  {k:<18}{v}" for k, v in r["features"].items())
        return (f"URL: {r['url']}\nScanned: {r['time']}\nResult: {r['verdict']} "
                f"({r['confidence']:.1f}%)\nSignals: {signs}\n"
                f"Advice: {advice(r['verdict'])}\n\nA prediction is an estimate, "
                f"not a guarantee. One signal alone does not prove harm.\n\n{table}")

    def clear(self):
        self.entry.delete(0, "end")
        self.output.delete("1.0", "end")
        self.verdict.configure(text="Enter a URL to check it", text_color=MUTED)
        self.last = None

    def batch(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return

        def work():
            df = pd.read_csv(path)
            df.columns = df.columns.str.strip().str.lower()
            if "url" not in df:
                raise ValueError("The CSV needs a 'url' column.")
            if not MODEL.exists():
                raise ValueError("Train a model first.")
            counts, bad = dict.fromkeys(COLORS, 0), 0
            for url in df["url"].dropna():
                try:
                    counts[scan(url)["verdict"]] += 1
                except ValueError:
                    bad += 1
            return f"Batch finished: {counts}. Invalid rows skipped: {bad}. See Scan History."
        self.run(work, lambda msg: messagebox.showinfo("Batch scan", msg))

    def pdf(self):
        if not self.last:
            return messagebox.showinfo("Report", "Scan a URL first.")
        path = filedialog.asksaveasfilename(defaultextension=".pdf")
        if path:
            style = getSampleStyleSheet()
            body = [Paragraph("PhishingGuard scan report", style["Title"]), Spacer(1, 12)]
            body += [Paragraph(escape(line) or "&nbsp;", style["Normal"])
                     for line in self.describe(self.last).splitlines()]
            try:
                SimpleDocTemplate(path).build(body)
                self.status.configure(text=f"Report saved: {path}")
            except OSError as e:
                messagebox.showerror("Report", str(e))

    def history(self, page):
        row = ctk.CTkFrame(page, fg_color=BG)
        row.pack(fill="x", pady=(0, 8))
        self.search = ctk.CTkEntry(row, placeholder_text="Search URL or date (YYYY-MM-DD)")
        self.search.pack(side="left", fill="x", expand=True)
        self.search.bind("<KeyRelease>", lambda e: self.refresh())
        self.filter = ctk.CTkOptionMenu(row, values=["All", *COLORS], fg_color=GREEN,
                                        button_color=DARK, command=lambda v: self.refresh())
        self.filter.pack(side="left", padx=8)
        for text, cmd in [("Export CSV", self.export), ("Delete selected", self.delete),
                          ("Clear all", self.wipe)]:
            self.button(row, text, cmd).pack(side="left", padx=3)
        cols = ("time", "verdict", "confidence", "url")
        self.tree = ttk.Treeview(page, columns=cols, show="headings")
        for c, w in zip(cols, (150, 90, 90, 500)):
            self.tree.heading(c, text=c.title())
            self.tree.column(c, width=w, stretch=c == "url")
        self.tree.pack(fill="both", expand=True)

    def rows(self):
        q, v = f"%{self.search.get()}%", self.filter.get()
        return sql("SELECT id,time,verdict,confidence,url FROM scans WHERE "
                   "(url LIKE ? OR time LIKE ?) AND (?='All' OR verdict=?) ORDER BY id DESC",
                   (q, q, v, v))

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv")
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8-sig") as f:
                    out = csv.writer(f)
                    out.writerow(["id", "time", "verdict", "confidence", "url"])
                    out.writerows([[safe_cell(v) for v in r] for r in self.rows()])
                self.status.configure(text=f"Exported: {path}")
            except OSError as e:
                messagebox.showerror("Export", str(e))

    def delete(self):
        for item in self.tree.selection():
            sql("DELETE FROM scans WHERE id=?", (item,))
        self.refresh()

    def wipe(self):
        if messagebox.askyesno("Clear history", "Permanently delete all scan records?"):
            sql("DELETE FROM scans")
            self.refresh()

    def model_page(self, page):
        self.button(page, "Train with dataset CSV", self.do_train).pack(anchor="w")
        self.report = ctk.CTkTextbox(page, fg_color=WHITE, text_color=TEXT,
                                     font=("Consolas", 13))
        self.report.pack(fill="both", expand=True, pady=10)
        try:
            text = joblib.load(MODEL)["report"]
        except Exception:
            text = "No trained model yet. Choose a labelled CSV to train one."
        self.write(self.report, text)

    def do_train(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            def done(text):
                scan.cache = None
                self.write(self.report, text)
            self.run(lambda: train(path), done)

    def refresh(self):
        if not hasattr(self, "tree"):
            return
        self.tree.delete(*self.tree.get_children())
        for i, time, verdict, conf, url in self.rows():
            self.tree.insert("", "end", iid=str(i), values=(time, verdict, f"{conf:.1f}%", url))
        counts = dict(sql("SELECT verdict,COUNT(*) FROM scans GROUP BY verdict"))
        total = sum(counts.values())
        self.kpi["Total scanned"].configure(text=total)
        for v in COLORS:
            self.kpi[v].configure(text=counts.get(v, 0))
        rate = counts.get("Phishing", 0) / total if total else 0
        self.kpi["Detection rate"].configure(text=f"{rate:.0%}")
        self.figure.clear()
        if total:
            a, b = self.figure.subplots(1, 2)
            names = [v for v in COLORS if counts.get(v)]
            a.pie([counts[v] for v in names], labels=names, autopct="%1.0f%%",
                  colors=[COLORS[v] for v in names], wedgeprops={"width": 0.4})
            a.set_title("Results")
            days = sql("SELECT substr(time,1,10) d,COUNT(*) FROM scans "
                       "GROUP BY d ORDER BY d DESC LIMIT 7")[::-1]
            b.bar([d[5:] for d, _ in days], [n for _, n in days], color=GREEN)
            b.set_title("Scans per day")
        else:
            self.figure.text(0.5, 0.5, "No scans yet. Open URL Scanner to start.",
                             ha="center", color=MUTED)
        self.canvas.draw_idle()


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    App().mainloop()
