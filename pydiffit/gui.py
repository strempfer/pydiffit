"""Tk interface of pydiffit (the logic lives in core.py).

Kept as a fallback for the Qt interface: ./pydiffit.sh --tk
"""

import os
import tkinter as tk
from tkinter import filedialog as tk_filedialog
from tkinter import messagebox as tk_messagebox
from tkinter import simpledialog, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np  # noqa: E402
from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.widgets import SpanSelector  # noqa: E402

from . import __version__  # noqa: E402
from .core import (  # noqa: E402
    BG_NAMES,
    CHECK,
    IS_MAC,
    LAYOUTS,
    METHODS,
    QUANTITIES,
    UNCHECK,
    BatchCore,
    Core,
    fmt,
    peak_of,
    set_backend,
)
from .models import PEAK_TYPES  # noqa: E402

MOD = "Command" if IS_MAC else "Control"
MOD_LABEL = "Cmd-" if IS_MAC else "Ctrl+"


def mono(size=None):
    """Fixed-width font: Menlo on macOS, the system's fixed font elsewhere."""
    import tkinter.font as tkfont

    if IS_MAC:
        return ("Menlo", size or 11)
    f = tkfont.nametofont("TkFixedFont").actual()
    return (f["family"], size or f["size"])


def ui_font(size=None, bold=False):
    """System UI font in a given size (instead of a named family like Helvetica)."""
    import tkinter.font as tkfont

    f = tkfont.nametofont("TkDefaultFont").actual()
    return (f["family"], size or f["size"], "bold") if bold else (f["family"], size or f["size"])


class App(Core, tk.Tk):
    def __init__(self, path=None):
        super().__init__()
        scale = os.environ.get("PYDIFFIT_SCALING")  # e.g. 2 on a high-resolution screen
        if scale:
            try:
                self.tk.call("tk", "scaling", float(scale))
            except (ValueError, tk.TclError):
                pass
        if not IS_MAC:
            st = ttk.Style(self)
            if "clam" in st.theme_names():  # nicer than Tk's 'default' on X11
                st.theme_use("clam")
        self.title(f"pydiffit {__version__}")
        try:
            self._icon = tk.PhotoImage(file=os.path.join(os.path.dirname(__file__), "icon.png"))
            self.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1800, sw - 40)}x{min(950, sh - 80)}+20+20")

        self.init_state()

        set_backend(TkBackend())
        self._build_menu()
        self._build()
        if path:
            self.open_path(path)

    def _build_menu(self):
        mb = tk.Menu(self)
        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Open file... (SPEC, ASCII, HDF5)", command=self.ask_open,
                      accelerator=f"{MOD_LABEL}O")
        m.add_command(label="Open folder of scans (HDF5, FIO)...", command=self.ask_open_folder)
        self.recent_menu = tk.Menu(m, tearoff=0)
        m.add_cascade(label="Open recent", menu=self.recent_menu)
        m.add_command(label="Reload (also finds new scans)", command=self.reload,
                      accelerator=f"{MOD_LABEL}R")
        m.add_command(label="HDF5 tree...", command=self.inspect_hdf5)
        m.add_separator()
        m.add_command(label="Load parameters... (GP)", command=self.load_params)
        m.add_command(label="Save parameters... (WP)", command=self.save_params)
        m.add_separator()
        m.add_command(label="Write data + fit... (WD)", command=self.export_curve)
        m.add_command(label="Append report to file... (LR FS)", command=self.save_report)
        m.add_command(label="Append to results table... (LR RE)", command=self.append_results)
        m.add_separator()
        m.add_command(label="Quit", command=self.destroy)
        mb.add_cascade(label="File", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Transform / combine data... (GD options)", command=self.data_dialog)
        m.add_command(label="Exclude region (drag on plot)", command=lambda: self.start_span("exclude"))
        m.add_command(label="Remove points (click on plot)", command=self.start_remove)
        m.add_command(label="Clear exclusions and removed points (XR RES)",
                      command=self.clear_exclusions)
        mb.add_cascade(label="Data", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="User function... (UF / HW u1..u10)", command=self.uf_dialog)
        m.add_command(label="Bose / form factor corrections... (BO, FF)", command=self.corr_dialog)
        m.add_command(label="Reorder peaks... (OR)", command=self.reorder_dialog)
        m.add_command(label="Clear model (all peaks and values)", command=self.clear_model_button)
        m.add_command(label="Cancel all constraints (LC CAN)", command=self.cancel_constraints)
        mb.add_cascade(label="Model", menu=m)

        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Fit (LS)", command=self.do_fit, accelerator=f"{MOD_LABEL}F")
        m.add_command(label="Undo", command=self.undo, accelerator=f"{MOD_LABEL}Z")
        m.add_command(label="Batch run on selected scans: fit or summation (AF)",
                      command=self.batch_fit)
        m.add_command(label="Load batch results...", command=self.load_batch_results)
        m.add_command(label="Summation integral... (SU)", command=self.summation_dialog)
        m.add_command(label="Long listing with data... (LR SL)", command=self.long_listing)
        mb.add_cascade(label="Fit", menu=m)

        m = tk.Menu(mb, tearoff=0)
        self.var_logy = tk.BooleanVar(value=False)
        self.var_logx = tk.BooleanVar(value=False)
        self.var_peaks = tk.BooleanVar(value=True)
        self.var_resid = tk.BooleanVar(value=True)
        m.add_checkbutton(label="log y (AX)", variable=self.var_logy, command=self.redraw)
        m.add_checkbutton(label="log x", variable=self.var_logx, command=self.redraw)
        m.add_checkbutton(label="Show individual peaks (PL ALL)", variable=self.var_peaks,
                          command=self.redraw)
        m.add_checkbutton(label="Show residuals", variable=self.var_resid, command=self.redraw)
        m.add_command(label="Labels and title... (NX, NY, TI)", command=self.labels_dialog)
        m.add_command(label="Autoscale (SC CAL)", command=lambda: self.redraw(autoscale=True))
        mb.add_cascade(label="Plot", menu=m)

        m = tk.Menu(mb, name="help", tearoff=0)
        m.add_command(label="pydiffit Help", command=lambda: self.open_help())
        for label, anchor in (("Quick start", "quick"), ("Peak types", "model"),
                              ("Batch fitting", "batch"),
                              ("diffit commands in pydiffit", "commands")):
            m.add_command(label=f"   {label}", command=lambda a=anchor: self.open_help(a))
        m.add_separator()
        m.add_command(label="Original diffit help (Brückel, Vrtis)...",
                      command=self.show_original_help)
        m.add_command(label="About pydiffit and history...", command=self.show_about)
        mb.add_cascade(label="Help", menu=m)
        self.config(menu=mb)
        for key, func in (("o", self.ask_open), ("f", self.do_fit), ("z", self.undo),
                          ("r", self.reload)):
            # 'break' keeps e.g. Ctrl+F from also moving the cursor in an entry field
            self.bind_all(f"<{MOD}-{key}>", lambda e, fn=func: (fn(), "break")[1])
        self.update_recent_menu()

    def show_about(self):
        win = tk.Toplevel(self)
        win.title("About pydiffit")
        win.resizable(False, False)
        f = ttk.Frame(win, padding=16)
        f.pack(fill=tk.BOTH, expand=True)
        ttk.Label(f, text=f"pydiffit {__version__}", font=ui_font(18, bold=True)).pack(
            anchor=tk.W)
        ttk.Label(f, text="Peak fitting and display of diffraction scans.\n"
                          "Python port of DIFFIT by Thomas Brückel and Mary Vrtis,\n"
                          "by Jörg Strempfer, Argonne National Laboratory.",
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(2, 10))
        ttk.Label(f, text="History", font=ui_font(13, bold=True)).pack(anchor=tk.W)
        g = ttk.Frame(f)
        g.pack(anchor=tk.W, pady=4)
        for r, (when, what) in enumerate(self.HISTORY):
            ttk.Label(g, text=when, font=ui_font(12, bold=True)).grid(
                row=r, column=0, sticky=tk.NW, padx=(0, 12), pady=2)
            ttk.Label(g, text=what, wraplength=460, justify=tk.LEFT).grid(
                row=r, column=1, sticky=tk.W, pady=2)
        ttk.Label(f, text="DIFFIT's peak definitions, background convention, resolution "
                          "convolution and corrections are kept, so results compare with the "
                          "Fortran program.", wraplength=560, justify=tk.LEFT,
                  foreground="gray").pack(anchor=tk.W, pady=(8, 8))
        b = ttk.Frame(f)
        b.pack(anchor=tk.E)
        ttk.Button(b, text="Help", command=self.open_help).pack(side=tk.LEFT)
        ttk.Button(b, text="Original diffit help",
                   command=self.show_original_help).pack(side=tk.LEFT)
        ttk.Button(b, text="Close", command=win.destroy).pack(side=tk.LEFT)

    def _build(self):
        import tkinter.font as tkfont

        bold = tkfont.nametofont("TkDefaultFont").copy()
        bold.configure(weight="bold")
        self._bold_font = bold  # keep a reference
        ttk.Style(self).configure("Bold.TButton", font=bold)
        # table rows tall enough for the font (aqua default 18 px clips the editor)
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        ttk.Style(self).configure("Treeview", rowheight=line + 4)
        pw = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pw.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(pw, padding=4)
        center = ttk.Frame(pw)
        right = ttk.Frame(pw, padding=4)
        pw.add(left, weight=0)
        pw.add(center, weight=1)
        pw.add(right, weight=1)
        self.panes = pw
        # set the dividers once the widgets have their final size (themes differ)
        self.after(50, self.set_default_panes)
        self.after(500, self.set_default_panes)

        # ---- left: data selection
        row = ttk.Frame(left)
        row.pack(fill=tk.X)
        ttk.Button(row, text="Open file...", command=self.ask_open).pack(side=tk.LEFT)
        ttk.Button(row, text="Open folder...", command=self.ask_open_folder).pack(side=tk.LEFT)
        ttk.Button(row, text="Reload", command=self.reload).pack(side=tk.LEFT)
        self.lbl_file = ttk.Label(left, text="no file", wraplength=250)
        self.lbl_file.pack(fill=tk.X, pady=2)
        ttk.Label(left, text="Scans (multi-select for batch):").pack(anchor=tk.W)
        lf = ttk.Frame(left)
        lf.pack(fill=tk.BOTH, expand=True)
        self.lst = tk.Listbox(lf, selectmode=tk.EXTENDED, width=36, exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.lst.yview)
        sbx = ttk.Scrollbar(lf, orient=tk.HORIZONTAL, command=self.lst.xview)
        self.lst.configure(yscrollcommand=sb.set, xscrollcommand=sbx.set)
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.lst.grid(row=0, column=0, sticky=tk.NSEW)
        sb.grid(row=0, column=1, sticky=tk.NS)
        sbx.grid(row=1, column=0, sticky=tk.EW)
        self.lst.bind("<<ListboxSelect>>", lambda ev: self.select_scan())
        nav = ttk.Frame(left)
        nav.pack(fill=tk.X)
        ttk.Button(nav, text="< Prev (GD -)", command=lambda: self.step_scan(-1)).pack(side=tk.LEFT)
        ttk.Button(nav, text="Next > (GD +)", command=lambda: self.step_scan(1)).pack(side=tk.LEFT)
        ttk.Label(nav, text="go to").pack(side=tk.LEFT)
        self.var_goto = tk.StringVar()
        en = ttk.Entry(nav, textvariable=self.var_goto, width=6)
        en.pack(side=tk.LEFT)
        en.bind("<Return>", lambda ev: self.goto_scan())
        rs = ttk.Frame(left)
        rs.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(rs, text="select").pack(side=tk.LEFT)
        self.var_rsel = []
        for lab in ("from", "to", "step"):
            v = tk.StringVar(value="1" if lab == "step" else "")
            e2 = ttk.Entry(rs, textvariable=v, width=6 if lab != "step" else 3)
            e2.pack(side=tk.LEFT)
            e2.bind("<Return>", lambda ev: self.select_range())
            self.var_rsel.append(v)
            if lab != "step":
                ttk.Label(rs, text="to" if lab == "from" else "step").pack(side=tk.LEFT)
        ttk.Button(rs, text="Select", width=6, command=self.select_range).pack(side=tk.LEFT)

        grid = ttk.Frame(left)
        grid.pack(fill=tk.X, pady=4)
        self.cb = {}
        for i, (key, lab) in enumerate([("x", "X"), ("y", "Y"), ("mon", "Monitor"),
                                         ("err", "Error")]):
            ttk.Label(grid, text=lab).grid(row=i, column=0, sticky=tk.W)
            c = ttk.Combobox(grid, state="readonly", width=26)
            c.grid(row=i, column=1, sticky=tk.EW)
            c.bind("<<ComboboxSelected>>", lambda ev, k=key: self.column_chosen(k))
            self.cb[key] = c
        self.var_norm = tk.StringVar(value="1")
        self.var_wa = tk.StringVar(value="1")
        self.var_wb = tk.StringVar(value="0")
        for r, (lab, var) in enumerate([("Mon. norm", self.var_norm),
                                        ("Weight A", self.var_wa), ("Weight B", self.var_wb)],
                                       start=4):
            ttk.Label(grid, text=lab).grid(row=r, column=0, sticky=tk.W)
            ent = ttk.Entry(grid, textvariable=var, width=10)
            ent.grid(row=r, column=1, sticky=tk.W)
            ent.bind("<Return>", lambda ev: self.load_xy())
        ttk.Label(left, text="weights A/(sigma^2+B); diffit used A=1, B=10",
                  foreground="gray").pack(anchor=tk.W)
        self.lbl_ops = ttk.Label(left, text="", foreground="firebrick", wraplength=250)
        self.lbl_ops.pack(anchor=tk.W)

        # ---- center: plot
        self.fig = Figure(figsize=(7, 6), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
        self.ax = self.fig.add_subplot(gs[0])
        self.axr = self.fig.add_subplot(gs[1], sharex=self.ax)
        self.canvas = FigureCanvasTkAgg(self.fig, master=center)
        self.toolbar = NavigationToolbar2Tk(self.canvas, center)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.span = SpanSelector(self.ax, self.on_span, "horizontal", useblit=True,
                                 props=dict(alpha=0.2, facecolor="tab:green"))
        self.span.set_active(False)

        # ---- right: model and fit
        mf = ttk.LabelFrame(right, text="Background and resolution", padding=4)
        mf.pack(fill=tk.X)
        ttk.Label(mf, text="Background").grid(row=0, column=0, sticky=tk.W)
        self.cb_bg = ttk.Combobox(mf, values=BG_NAMES, state="readonly", width=10)
        self.cb_bg.set("linear")
        self.cb_bg.grid(row=0, column=1, sticky=tk.W)
        self.cb_bg.bind("<<ComboboxSelected>>", lambda ev: self.change_bg())
        ttk.Label(mf, text="  Resolution HWHM (HW)").grid(row=0, column=2, sticky=tk.W)
        self.var_hw = tk.StringVar(value="0")
        e = ttk.Entry(mf, textvariable=self.var_hw, width=9)
        e.grid(row=0, column=3, sticky=tk.W)
        e.bind("<Return>", lambda ev: self.change_hw())

        pk = ttk.LabelFrame(right, text="Peaks (TC: double-click a peak to change its type)", padding=4)
        pk.pack(fill=tk.X, pady=3)
        self.ptree = ttk.Treeview(pk, columns=("type", "desc"), height=4, selectmode="browse")
        self.ptree.heading("#0", text="#")
        self.ptree.column("#0", width=40, stretch=False)
        self.ptree.heading("type", text="type")
        self.ptree.column("type", width=70, stretch=False)
        self.ptree.heading("desc", text="shape")
        self.ptree.column("desc", width=230)
        self.ptree.pack(fill=tk.X)
        self.ptree.bind("<Double-1>", self.on_ptree_double)
        b1 = ttk.Frame(pk)
        b1.pack(fill=tk.X, pady=2)
        ttk.Label(b1, text="type").pack(side=tk.LEFT)
        self.cb_type = ttk.Combobox(b1, values=list(PEAK_TYPES), state="readonly", width=8)
        self.cb_type.set("gauss")
        self.cb_type.pack(side=tk.LEFT)
        ttk.Button(b1, text="Add (click plot)", command=self.start_add_peak).pack(side=tk.LEFT)
        ttk.Button(b1, text="Add component", command=self.add_component).pack(side=tk.LEFT)
        ttk.Button(b1, text="Set type", command=self.set_type_selected).pack(side=tk.LEFT)
        self.var_link = tk.BooleanVar(value=True)
        ttk.Checkbutton(b1, text="component shares center", variable=self.var_link).pack(
            side=tk.LEFT, padx=(4, 0))
        b2 = ttk.Frame(pk)
        b2.pack(fill=tk.X)
        ttk.Button(b2, text="Remove", command=self.remove_peak).pack(side=tk.LEFT)
        ttk.Button(b2, text="Clear model", command=self.clear_model_button).pack(side=tk.LEFT)
        ttk.Button(b2, text="Up", width=4, command=lambda: self.move_peak(-1)).pack(side=tk.LEFT)
        ttk.Button(b2, text="Down", width=5, command=lambda: self.move_peak(1)).pack(side=tk.LEFT)
        ttk.Button(b2, text="Duplicate", command=self.duplicate_peak).pack(side=tk.LEFT)
        b3 = ttk.Frame(pk)
        b3.pack(fill=tk.X, pady=2)
        ttk.Button(b3, text="Estimate (ES)", style="Bold.TButton",
                   command=self.estimate).pack(side=tk.LEFT)
        ttk.Label(b3, text="N").pack(side=tk.LEFT)
        self.var_nest = tk.StringVar(value="0")
        ttk.Spinbox(b3, from_=0, to=10, width=3, textvariable=self.var_nest).pack(side=tk.LEFT)
        self.var_keep = tk.BooleanVar(value=False)
        ttk.Checkbutton(b3, text="keep current peaks (ES -N)", variable=self.var_keep).pack(
            side=tk.LEFT)

        rf = ttk.LabelFrame(right, text="Fit range (XR)", padding=4)
        rf.pack(fill=tk.X)
        self.var_xmin = tk.StringVar()
        self.var_xmax = tk.StringVar()
        for col, (lab, var) in enumerate([("min", self.var_xmin), ("max", self.var_xmax)]):
            ttk.Label(rf, text=lab).grid(row=0, column=2 * col)
            en = ttk.Entry(rf, textvariable=var, width=10)
            en.grid(row=0, column=2 * col + 1)
            en.bind("<Return>", lambda ev: self.user_range())
        ttk.Button(rf, text="Drag", width=5, command=lambda: self.start_span("range")).grid(
            row=0, column=4)
        ttk.Button(rf, text="Full", width=5, command=self.full_range).grid(row=0, column=5)
        ttk.Button(rf, text="Exclude", width=7,
                   command=lambda: self.start_span("exclude")).grid(row=1, column=0, columnspan=2)
        ttk.Button(rf, text="Remove pts", width=9, command=self.start_remove).grid(
            row=1, column=2, columnspan=2)
        ttk.Button(rf, text="Clear excl.", width=9, command=self.clear_exclusions).grid(
            row=1, column=4, columnspan=2)

        pf = ttk.LabelFrame(right, text="Parameters (CP: double-click edits, click vary "
                            "toggles, right-click for more)", padding=4)
        pf.pack(fill=tk.BOTH, expand=True, pady=3)
        cols = ("value", "error", "vary", "min", "max", "expr")
        self.tree = ttk.Treeview(pf, columns=cols, height=10)
        self.tree.heading("#0", text="name")
        self.tree.column("#0", width=120, stretch=False)
        widths = dict(value=85, error=70, vary=38, min=55, max=55, expr=100)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=widths[c],
                             anchor=tk.CENTER if c == "vary" else (tk.E if c != "expr" else tk.W))
        sbt = ttk.Scrollbar(pf, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sbt.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sbt.pack(side=tk.LEFT, fill=tk.Y)
        self.tree.bind("<Double-1>", self.on_tree_double)
        self.tree.bind("<Button-1>", self.on_tree_click)
        # right-click menu: Button-3 everywhere; on macOS also Button-2 and Ctrl-click
        # (on Linux Button-2 is the middle button)
        self.tree.bind("<Button-3>", self.on_tree_menu)
        if IS_MAC:
            self.tree.bind("<Button-2>", self.on_tree_menu)
            self.tree.bind("<Control-Button-1>", self.on_tree_menu)

        ff = ttk.Frame(right)
        ff.pack(fill=tk.X)
        ttk.Button(ff, text="FIT (LS)", style="Bold.TButton", command=self.do_fit).pack(side=tk.LEFT)
        ttk.Button(ff, text="Undo", command=self.undo).pack(side=tk.LEFT)
        ttk.Button(ff, text="Batch run", style="Bold.TButton",
                   command=self.batch_fit).pack(side=tk.LEFT)
        ttk.Label(ff, text=" method").pack(side=tk.LEFT)
        self.cb_method = ttk.Combobox(ff, values=list(METHODS), state="readonly", width=20)
        self.cb_method.set("least squares")
        self.cb_method.pack(side=tk.LEFT)
        ttk.Label(ff, text="max evals").pack(side=tk.LEFT)
        self.var_maxfev = tk.StringVar(value="2000")
        ttk.Entry(ff, textvariable=self.var_maxfev, width=6).pack(side=tk.LEFT)

        sf = ttk.Frame(right)
        sf.pack(fill=tk.X, pady=(3, 0))
        ttk.Button(sf, text="SUM (SU)", style="Bold.TButton",
                   command=lambda: self.run_summation(long=False)).pack(side=tk.LEFT)
        ttk.Label(sf, text=" background points: left").pack(side=tk.LEFT)
        self.var_su_left = tk.StringVar(value="5")
        self.var_su_right = tk.StringVar(value="5")
        e1 = ttk.Entry(sf, textvariable=self.var_su_left, width=4)
        e1.pack(side=tk.LEFT)
        ttk.Label(sf, text="right").pack(side=tk.LEFT)
        e2 = ttk.Entry(sf, textvariable=self.var_su_right, width=4)
        e2.pack(side=tk.LEFT)
        for e_ in (e1, e2):
            e_.bind("<Return>", lambda ev: self.run_summation(long=False))
        ttk.Button(sf, text="SU SL (with data)",
                   command=lambda: self.run_summation(long=True)).pack(side=tk.LEFT, padx=(6, 0))

        tf = ttk.Frame(right)
        tf.pack(fill=tk.BOTH, expand=False, pady=3)
        self.txt = tk.Text(tf, height=12, width=54, font=mono(10), wrap=tk.NONE)
        tsy = ttk.Scrollbar(tf, command=self.txt.yview)
        tsx = ttk.Scrollbar(tf, orient=tk.HORIZONTAL, command=self.txt.xview)
        self.txt.configure(yscrollcommand=tsy.set, xscrollcommand=tsx.set)
        tf.columnconfigure(0, weight=1)
        self.txt.grid(row=0, column=0, sticky=tk.NSEW)
        tsy.grid(row=0, column=1, sticky=tk.NS)
        tsx.grid(row=1, column=0, sticky=tk.EW)

        self.status = ttk.Label(self, text="Open a data file to start.", relief=tk.SUNKEN,
                                anchor=tk.W)
        self.status.pack(fill=tk.X, side=tk.BOTTOM)
        self.refresh_tree()

    def set_default_panes(self):
        """Scan list at its natural width; plot and fit panel share the rest equally, but the
        fit panel gets at least the width it needs (leaving the plot >= 450 px)."""
        self.update_idletasks()
        total = self.panes.winfo_width()
        if total < 100:
            self.after(50, self.set_default_panes)
            return
        # full natural width of the scan panel (buttons, column selectors), max 450 px
        left = min(450, self.nametowidget(self.panes.panes()[0]).winfo_reqwidth() + 10)
        need = self.nametowidget(self.panes.panes()[2]).winfo_reqwidth()
        right = max((total - left) // 2, min(need, total - left - 450))
        self.panes.sashpos(0, left)
        self.panes.sashpos(1, total - right)
        # the divider bars take space too (0 px on macOS, about 6 px with 'clam')
        self.update_idletasks()
        widths = [self.nametowidget(p).winfo_width() for p in self.panes.panes()]
        bar = max(0, (total - sum(widths)) // 2)
        if bar:
            self.panes.sashpos(1, total - right - bar)

    def set_status(self, msg):
        self.status.configure(text=msg)

    def update_recent_menu(self):
        m = self.recent_menu
        m.delete(0, tk.END)
        for kind, path in self.settings.get("recent", []):
            label = (f"{os.path.basename(path)}/   ({os.path.dirname(path)})" if kind == "folder"
                     else f"{os.path.basename(path)}   ({os.path.dirname(path)})")
            m.add_command(label=label, command=lambda k=kind, p=path: self.open_recent(k, p))
        if not self.settings.get("recent"):
            m.add_command(label="(empty)", state=tk.DISABLED)

    def on_ptree_double(self, ev):
        """Double-click on a peak's type: popup menu with all types at the pointer."""
        iid = self.ptree.identify_row(ev.y)
        if not iid:
            return
        self.ptree.selection_set(iid)
        k = int(iid)
        current = self.model.peaks[k - 1]
        menu = tk.Menu(self, tearoff=0)
        choice = tk.StringVar(value=current)
        for kind, (desc, *_rest) in PEAK_TYPES.items():
            menu.add_radiobutton(label=f"{kind:<9} {desc}", variable=choice, value=kind,
                                 command=lambda kd=kind: kd != current and
                                 self.set_peak_type(k, kd))
        self._type_menu = (menu, choice)  # keep references while the menu is open
        menu.tk_popup(ev.x_root, ev.y_root)

    def refresh_tree(self):
        psel = self.ptree.selection() if hasattr(self, "ptree") else ()
        self.ptree.delete(*self.ptree.get_children())
        for k, kind in enumerate(self.model.peaks, start=1):
            desc = PEAK_TYPES[kind][0]
            if kind == "uf":
                desc = f"user: {self.model.uf_expr}"
            self.ptree.insert("", tk.END, iid=str(k), text=str(k), values=(kind, desc))
        if psel and self.ptree.exists(psel[0]):
            self.ptree.selection_set(psel[0])
        tsel = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        for name, p in self.params.items():
            if name.startswith("bg") and int(name[2]) > self.model.bg_order:
                continue
            label = name
            k = peak_of(name)
            if k and name.endswith("_height"):
                label = f"{name} [{self.model.peaks[k - 1]}]"
            vary = "=" if p.expr else (CHECK if p.vary else UNCHECK)
            self.tree.insert("", tk.END, iid=name, text=label, values=(
                fmt(p.value), fmt(p.stderr), vary,
                fmt(p.min) if np.isfinite(p.min) else "",
                fmt(p.max) if np.isfinite(p.max) else "", p.expr or ""))
        for s in tsel:
            if self.tree.exists(s):
                self.tree.selection_add(s)

    def on_tree_click(self, ev):
        if self.tree.identify_column(ev.x) != "#3":
            return None
        iid = self.tree.identify_row(ev.y)
        if not iid:
            return None
        self.toggle_vary(iid)
        return "break"

    def on_tree_menu(self, ev):
        iid = self.tree.identify_row(ev.y)
        menu = tk.Menu(self, tearoff=0)
        if iid:
            self.tree.selection_set(iid)
            menu.add_command(label=f"Fix {iid}", command=lambda: self.toggle_vary(iid, False))
            menu.add_command(label=f"Free {iid}", command=lambda: self.toggle_vary(iid, True))
            menu.add_command(label="Constrain with expression... (LC)",
                             command=lambda: self.ask_expr(iid))
            suffix = iid.split("_", 1)[1] if "_" in iid else None
            if suffix:
                sub = tk.Menu(menu, tearoff=0)
                for other in self.params:
                    if other != iid and other.endswith("_" + suffix):
                        sub.add_command(label=other,
                                        command=lambda o=other: self.set_expr(iid, o))
                        sub.add_command(label=f"{other} * factor...",
                                        command=lambda o=other: self.ask_expr(iid, f"{o} * 1.0"))
                menu.add_cascade(label="Set equal to", menu=sub)
            menu.add_command(label="Remove constraint", command=lambda: self.set_expr(iid, ""))
            menu.add_command(label="Clear bounds", command=lambda: self.clear_bounds(iid))
            menu.add_separator()
        for suffix, lab in (("_height", "heights"), ("_center", "centers"),
                            ("_hwhm", "widths")):
            menu.add_command(label=f"Fix all {lab}",
                             command=lambda s=suffix: self.set_vary_group(s, False))
            menu.add_command(label=f"Free all {lab}",
                             command=lambda s=suffix: self.set_vary_group(s, True))
        menu.add_command(label="Fix background", command=lambda: self.set_bg_vary(False))
        menu.add_command(label="Free background", command=lambda: self.set_bg_vary(True))
        menu.add_command(label="Free everything", command=lambda: self.set_vary_group("all", True))
        menu.tk_popup(ev.x_root, ev.y_root)

    def on_tree_double(self, ev):
        iid = self.tree.identify_row(ev.y)
        col = self.tree.identify_column(ev.x)
        if not iid or col in ("#0", "#2", "#3"):
            return
        cname = self.tree["columns"][int(col[1:]) - 1]
        if cname == "expr":
            self.ask_expr(iid)
            return
        p = self.params[iid]
        x, y, w, h = self.tree.bbox(iid, col)
        # flat classic entry: fits the row, no large focus ring over the digits
        ent = tk.Entry(self.tree, relief=tk.FLAT, borderwidth=0, highlightthickness=1,
                       highlightcolor="#4a90d9", highlightbackground="#4a90d9",
                       justify=tk.RIGHT, font="TkDefaultFont")
        ent.insert(0, self.tree.set(iid, cname))
        ent.select_range(0, tk.END)
        ent.place(x=x, y=y, width=max(w, 80), height=h)
        ent.focus_set()

        def commit(_ev=None):
            if not ent.winfo_exists():
                return
            txt = ent.get().strip()
            ent.destroy()
            try:
                self.push_undo()
                if cname == "value":
                    p.value = float(txt)
                    self.params.update_constraints()
                elif cname == "min":
                    p.min = float(txt) if txt else -np.inf
                elif cname == "max":
                    p.max = float(txt) if txt else np.inf
            except Exception as exc:
                tk_messagebox.showerror("Invalid entry", str(exc))
            self.refresh_tree()
            self.redraw()

        ent.bind("<Return>", commit)
        ent.bind("<FocusOut>", commit)
        ent.bind("<Escape>", lambda _ev: ent.destroy())

    def selected_peak(self):
        sel = self.ptree.selection()
        if sel:
            return int(sel[0])
        sel = self.tree.selection()
        if sel and peak_of(sel[0]):
            return peak_of(sel[0])
        return None

    # ---------------------------------------------------------------- core hooks
    def process_events(self):
        self.update()

    def set_busy(self, busy):
        self.config(cursor="watch" if busy else "")
        self.update_idletasks()

    def bind_escape(self, func):
        self.bind("<Escape>", lambda e: func())

    def select_peak_row(self, k):
        if self.ptree.exists(str(k)):
            self.ptree.selection_set(str(k))

    def status_text(self):
        return self.status.cget("text")

    def quit_app(self):
        self.destroy()


class TkBackend:
    """Message boxes, file dialogs, forms and windows for core.set_backend."""

    showerror = staticmethod(tk_messagebox.showerror)
    showinfo = staticmethod(tk_messagebox.showinfo)
    askopenfilename = staticmethod(tk_filedialog.askopenfilename)
    asksaveasfilename = staticmethod(tk_filedialog.asksaveasfilename)
    askdirectory = staticmethod(tk_filedialog.askdirectory)
    askstring = staticmethod(simpledialog.askstring)

    @staticmethod
    def form(master, title, fields, note=""):
        return TkFormDialog(master, title, fields, note=note).result

    @staticmethod
    def text_window(master, title, text):
        return TkTextWindow(master, title, text)

    @staticmethod
    def batch_window(master, rows, peaks=None, **kw):
        return TkBatchWindow(master, rows, peaks, **kw)

class TkTextWindow(tk.Toplevel):
    """Read-only listing with Copy and Save buttons."""

    def __init__(self, master, title, text):
        super().__init__(master)
        self.title(title)
        self.geometry("1000x650")
        self.text = text
        bar = ttk.Frame(self, padding=4)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Copy", command=self.copy).pack(side=tk.LEFT)
        ttk.Button(bar, text="Save...", command=self.save).pack(side=tk.LEFT)
        f = ttk.Frame(self)
        f.pack(fill=tk.BOTH, expand=True)
        t = tk.Text(f, font=mono(11), wrap=tk.NONE)
        sy = ttk.Scrollbar(f, command=t.yview)
        sx = ttk.Scrollbar(f, orient=tk.HORIZONTAL, command=t.xview)
        t.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        t.grid(row=0, column=0, sticky=tk.NSEW)
        sy.grid(row=0, column=1, sticky=tk.NS)
        sx.grid(row=1, column=0, sticky=tk.EW)
        t.insert("1.0", text)
        t.configure(state=tk.DISABLED)

    def copy(self):
        self.clipboard_clear()
        self.clipboard_append(self.text)

    def save(self):
        p = tk_filedialog.asksaveasfilename(parent=self, defaultextension=".txt")
        if p:
            with open(p, "w") as f:
                f.write(self.text + "\n")


class TkFormDialog(simpledialog.Dialog):
    """Small form: fields are (label, default) or (label, (default, choices))."""

    def __init__(self, master, title, fields, note=""):
        self.fields = fields
        self.note = note
        self.result = None
        super().__init__(master, title)

    def body(self, master):
        self.widgets = []
        for r, (lab, default) in enumerate(self.fields):
            ttk.Label(master, text=lab).grid(row=r, column=0, sticky=tk.W, padx=4, pady=1)
            if isinstance(default, tuple):
                w = ttk.Combobox(master, values=default[1], state="readonly", width=40)
                w.set(default[0])
            else:
                w = ttk.Entry(master, width=42)
                w.insert(0, default)
            w.grid(row=r, column=1, sticky=tk.W, padx=4, pady=1)
            self.widgets.append(w)
        if self.note:
            ttk.Label(master, text=self.note, wraplength=520, foreground="gray").grid(
                row=len(self.fields), column=0, columnspan=2, sticky=tk.W, padx=4, pady=4)
        return self.widgets[0]

    def apply(self):
        self.result = [w.get() for w in self.widgets]


class TkBatchWindow(BatchCore, tk.Toplevel):
    def __init__(self, master, rows, peaks=None, raw_rows=None, assignments=None,
                 title="Batch fit results"):
        super().__init__(master)
        self.master_app = master
        self.title(title)
        self.geometry("1250x750")
        self.rows = rows
        self.raw_rows = raw_rows or rows
        self.assignments = assignments
        keys = []
        for r in rows:
            for k in r:
                if k not in keys and not k.startswith("_"):
                    keys.append(k)
        self.keys = keys
        self.peaks = peaks or []
        self.npk = max([peak_of(k) or 0 for k in keys] + [0])
        numeric = [k for k in keys if k not in ("scan", "ok", "peaks", "su_points_left_right")
                   and not k.endswith("_err")]
        if not self.peaks:
            longest = max((r.get("peaks", "").split() for r in rows), key=len, default=[])
            self.peaks = longest

        pw = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pw.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(pw, padding=6)
        mid = ttk.Frame(pw)
        pw.add(left, weight=0)
        pw.add(mid, weight=3)

        # ---- x axis: scan number, temperature or any other quantity
        xf = ttk.LabelFrame(left, text="x axis", padding=4)
        xf.grid(row=0, column=0, columnspan=12, sticky=tk.EW)
        self.temps = self.temperature_keys(numeric)
        self.var_xmode = tk.StringVar(value="scan")
        ttk.Radiobutton(xf, text="scan number", value="scan", variable=self.var_xmode,
                        command=self.plot).grid(row=0, column=0, sticky=tk.W)
        rb = ttk.Radiobutton(xf, text="temperature", value="temp", variable=self.var_xmode,
                             command=self.plot)
        rb.grid(row=1, column=0, sticky=tk.W)
        self.ct = ttk.Combobox(xf, values=self.temps, state="readonly", width=24)
        if self.temps:
            self.ct.set(self.temps[0])
        else:
            rb.state(["disabled"])
            self.ct.set("no temperature found")
            self.ct.state(["disabled"])
        self.ct.grid(row=1, column=1, sticky=tk.W)
        self.ct.bind("<<ComboboxSelected>>", lambda e: (self.var_xmode.set("temp"), self.plot()))
        ttk.Radiobutton(xf, text="other /\nmetadata", value="other", variable=self.var_xmode,
                        command=self.plot).grid(row=2, column=0, rowspan=2, sticky=tk.W)
        # only quantities that change between the scans are useful as x
        self.x_choices = [k for k in numeric if k in ("scan_number", "list_index")
                          or (not peak_of(k) and self.varies(k))]
        self.cx = ttk.Combobox(xf, values=self.x_choices, state="readonly", width=30)
        self.cx.set("scan_number" if "scan_number" in numeric else numeric[0])
        self.cx.grid(row=2, column=1, sticky=tk.W)
        self.cx.bind("<<ComboboxSelected>>", lambda e: (self.var_xmode.set("other"), self.plot()))
        ff = ttk.Frame(xf)
        ff.grid(row=3, column=1, sticky=tk.W)
        ttk.Label(ff, text="filter").pack(side=tk.LEFT)
        self.var_xfilter = tk.StringVar()
        fe = ttk.Entry(ff, textvariable=self.var_xfilter, width=16)
        fe.pack(side=tk.LEFT)
        self.var_xfilter.trace_add("write", lambda *a: self.filter_x())
        self.lbl_xcount = ttk.Label(ff, text=f"{len(self.x_choices)} varying",
                                    foreground="gray")
        self.lbl_xcount.pack(side=tk.LEFT, padx=4)
        self.var_xerr = tk.BooleanVar(value=True)
        ttk.Checkbutton(xf, text="x error bars (spread during scan, where known)",
                        variable=self.var_xerr, command=self.plot).grid(
            row=4, column=0, columnspan=2, sticky=tk.W)

        g = ttk.LabelFrame(left, text="Peak parameters", padding=4)
        g.grid(row=1, column=0, columnspan=12, sticky=tk.EW, pady=6)
        self.sel = {}
        ttk.Label(g, text="").grid(row=0, column=0)
        for k in range(1, self.npk + 1):
            kind = self.peaks[k - 1] if k <= len(self.peaks) else ""
            lab = ttk.Label(g, text=f"{k}\n{kind}", justify=tk.CENTER)
            lab.grid(row=0, column=k, padx=2)
            lab.bind("<Button-1>", lambda e, k=k: self.toggle_column(k))
        ttk.Label(g, text="all").grid(row=0, column=self.npk + 1, padx=4)
        for r, (q, qlab) in enumerate(QUANTITIES, start=1):
            if not any(f"p{k}_{q}" in keys for k in range(1, self.npk + 1)):
                continue
            ttk.Label(g, text=qlab).grid(row=r, column=0, sticky=tk.W)
            for k in range(1, self.npk + 1):
                key = f"p{k}_{q}"
                if key not in keys or not any(np.isfinite(row.get(key, np.nan))
                                              for row in rows):
                    continue
                v = tk.BooleanVar(value=(q == "integral" if any(
                    f"p{j}_integral" in keys for j in range(1, self.npk + 1)) else q == "height"))
                ttk.Checkbutton(g, variable=v, command=self.plot).grid(row=r, column=k)
                self.sel[key] = v
            ttk.Button(g, text="all", width=3,
                       command=lambda q=q: self.toggle_row(q)).grid(row=r, column=self.npk + 1)

        o = ttk.LabelFrame(left, text="Other", padding=4)
        o.grid(row=2, column=0, columnspan=12, sticky=tk.NSEW)
        left.rowconfigure(2, weight=1)
        others = [k for k in numeric if not peak_of(k) and k not in ("scan_number", "list_index")
                  and (self.varies(k) or not k.startswith(("md:", "<", "T_")))]
        of = ttk.Frame(o)
        of.pack(fill=tk.X)
        ttk.Label(of, text="filter").pack(side=tk.LEFT)
        self.var_ofilter = tk.StringVar()
        ttk.Entry(of, textvariable=self.var_ofilter, width=18).pack(side=tk.LEFT)
        self.var_ofilter.trace_add("write", lambda *a: self.fill_others())
        self.lst_other = tk.Listbox(o, selectmode=tk.MULTIPLE, height=10, exportselection=False,
                                    width=30)
        self.all_others = others
        self.other_sel = set()
        self.others = []
        self.lst_other.pack(fill=tk.BOTH, expand=True)
        self.lst_other.bind("<<ListboxSelect>>", lambda e: self.others_selected())
        if not self.sel and "su_integral" in self.all_others:  # summation run
            self.other_sel = {"su_integral"}
        self.fill_others()

        opt = ttk.Frame(left)
        opt.grid(row=3, column=0, columnspan=12, sticky=tk.W, pady=4)
        ttk.Label(opt, text="layout").grid(row=0, column=0, sticky=tk.W)
        self.cb_layout = ttk.Combobox(opt, values=LAYOUTS, state="readonly", width=32)
        self.cb_layout.set(LAYOUTS[0])
        self.cb_layout.grid(row=0, column=1, sticky=tk.W)
        self.cb_layout.bind("<<ComboboxSelected>>", lambda e: self.plot())
        self.var_err = tk.BooleanVar(value=True)
        self.var_line = tk.BooleanVar(value=True)
        self.var_logy = tk.BooleanVar(value=False)
        self.var_failed = tk.BooleanVar(value=True)
        for i, (t, v) in enumerate([("error bars", self.var_err), ("lines", self.var_line),
                                    ("log y", self.var_logy),
                                    ("show failed fits (open symbols)", self.var_failed)]):
            ttk.Checkbutton(opt, text=t, variable=v, command=self.plot).grid(
                row=1 + i // 2, column=i % 2, sticky=tk.W)
        bt = ttk.Frame(left)
        bt.grid(row=4, column=0, columnspan=12, sticky=tk.W)
        ttk.Button(bt, text="Save CSV", command=self.save).pack(side=tk.LEFT)
        ttk.Button(bt, text="Save plot", command=self.save_plot).pack(side=tk.LEFT)
        ttk.Button(bt, text="Table", command=self.show_table).pack(side=tk.LEFT)
        ttk.Button(bt, text="Save results", command=self.save_results).pack(side=tk.LEFT)
        ttk.Button(bt, text="Load results",
                   command=self.master_app.load_batch_results).pack(side=tk.LEFT)
        nbad = sum(not r["ok"] for r in rows)
        txt = f"{len(rows)} scans, {nbad} failed" if nbad else f"{len(rows)} scans"
        if assignments is not None:
            txt += (".\nPeaks are matched between scans by position and numbered "
                    "left to right")
        ttk.Label(left, text=txt + ". Click a point to show that fit.",
                  foreground="firebrick" if nbad else "gray").grid(
            row=5, column=0, columnspan=12, sticky=tk.W)

        # ---- plot
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=mid)
        NavigationToolbar2Tk(self.canvas, mid).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("pick_event", self.on_pick)
        self.plot()

    # window helpers for BatchCore.replace_row
    def is_open(self):
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def window_title(self):
        return self.title()

    def window_geometry(self):
        return self.geometry()

    def set_window_geometry(self, g):
        self.geometry(g)

    def close_window(self):
        self.destroy()

    # ---------------------------------------------------------------- selection
    def show_table(self):
        win = tk.Toplevel(self)
        win.title("Batch results table")
        cols = [k for k in self.keys if k != "scan"]
        tv = ttk.Treeview(win, columns=cols, show="headings", height=25)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=90, anchor=tk.E)
        for r in self.rows:
            tv.insert("", tk.END, values=[fmt(r[c]) if isinstance(r.get(c), float)
                                          else r.get(c, "") for c in cols])
        sx = ttk.Scrollbar(win, orient=tk.HORIZONTAL, command=tv.xview)
        sy = ttk.Scrollbar(win, command=tv.yview)
        tv.configure(xscrollcommand=sx.set, yscrollcommand=sy.set)
        sy.pack(side=tk.RIGHT, fill=tk.Y)
        sx.pack(side=tk.BOTTOM, fill=tk.X)
        tv.pack(fill=tk.BOTH, expand=True)



def main():
    import sys

    path = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    app = App(path)
    app.mainloop()


if __name__ == "__main__":
    main()
