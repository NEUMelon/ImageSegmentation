"""Interactive CPU viewer. Tkinter is supplied with the standard Windows Python build."""
import argparse
import base64
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from crackseg import Settings, staged_trace
from crackseg.core import relative, long_regions, otsu
from crackseg.data import save_png, read_gray
from demo import phantom


def compare(gray, exposure=40, span=70):
    g = gray.copy()
    g[:, :g.shape[1]//2] = np.rint(g[:, :g.shape[1]//2]*(exposure/100.)).astype(np.uint8)
    z = staged_trace(g, Settings(span=span))
    smooth = z["smooth"]
    d = relative(smooth, cv2.blur(smooth, (61, 61), borderType=cv2.BORDER_REPLICATE))
    mean = long_regions(d > otsu(d), span)
    strict = long_regions(z["strong"], span) & z["local"]
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    m = z["mask"]
    vis[m] = np.rint(.24*vis[m]+.76*np.array([183, 238, 10])).astype(np.uint8)
    panels = [g, mean, z["dark"], strict, m, vis]
    return [255*p.astype(np.uint8) if p.dtype == bool else p for p in panels], z


class Viewer:
    def __init__(self, root, filename=None):
        self.root = root
        self.root.title("阴影下的表面裂缝分割")
        self.root.configure(bg="#f2f6fa")
        self.font = "Microsoft YaHei"
        self.pending = None
        self.frames = []
        self.span = tk.IntVar(value=70)
        self.gain = tk.IntVar(value=40)
        self.scale = min(1., self.root.winfo_screenwidth()/1300,
                         self.root.winfo_screenheight()/895)
        self.w, self.h = round(390*self.scale), round(252*self.scale)
        header = tk.Frame(root, bg="#083d6c", padx=22, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="表面裂缝分割", font=(self.font, 17, "bold"),
                 bg="#083d6c", fg="white").pack(side="left")
        self.source = tk.Label(header, bg="#083d6c", fg="#dcf7fa", font=(self.font,11))
        self.source.pack(side="right")
        bar = tk.Frame(root, bg="#ffffff", padx=18, pady=7)
        bar.pack(fill="x")
        for text, fn in (("打开图片", self.open), ("保存掩码", self.save)):
            ttk.Button(bar, text=text, command=fn).pack(side="left", padx=5)
        for name, var, lo, hi in [("左半幅亮度 (%)",self.gain,20,100),
                                  ("最小跨度 (px)",self.span,5,120)]:
            tk.Label(bar, text=name, bg="white", fg="#133c60",
                     font=(self.font,10)).pack(side="left",padx=(16,2))
            tk.Scale(bar, variable=var, from_=lo, to=hi, length=round(196*self.scale),
                     orient="horizontal", bg="white", fg="#076b68", troughcolor="#d4e6ee",
                     bd=0, highlightthickness=0, command=self.schedule).pack(side="left")
        frame = tk.Frame(root, bg="#f2f6fa", padx=10, pady=5)
        frame.pack()
        names = ["输入图像", "均值校正的误检", "相对暗度特征", "先用严格阈值筛选", "分阶段筛选结果", "预测叠加"]
        for j, name in enumerate(names):
            r, c = 2*(j//3), j%3
            tk.Label(frame, text=name, font=(self.font,11,"bold"), bg="#f2f6fa",
                     fg="#074871", pady=5).grid(row=r,column=c)
            slot = tk.Label(frame, bg="#112435", bd=0)
            slot.grid(row=r+1, column=c, padx=5)
            self.frames.append(slot)
        self.info = tk.Label(root, font=(self.font,10), fg="#026d6a", bg="#f2f6fa", pady=9)
        self.info.pack(fill="x")
        self.show(filename)

    def show(self, path):
        if path:
            self.gray = read_gray(path)
            self.source.configure(text=Path(path).name[:48])
        else:
            self.gray = phantom()[0]
            self.source.configure(text="程序生成的测试图")
        self.render()

    def schedule(self, _):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(90, self.render)

    def render(self):
        self.pending = None
        images, z = compare(self.gray, self.gain.get(), self.span.get())
        self.images = images
        for j, (slot, img) in enumerate(zip(self.frames, images)):
            h, w = img.shape[:2]
            r = min(self.w/w, self.h/h)
            sw, sh = max(1, round(w*r)), max(1, round(h*r))
            interp = cv2.INTER_NEAREST if j in (1,3,4) else cv2.INTER_AREA
            small = cv2.resize(img, (sw, sh), interpolation=interp)
            dx, dy = self.w-sw, self.h-sh
            pane = cv2.copyMakeBorder(small, dy//2, dy-dy//2, dx//2, dx-dx//2,
                                      cv2.BORDER_CONSTANT, value=(20, 32, 46))
            data = base64.b64encode(cv2.imencode(".png", pane)[1]).decode("ascii")
            slot.img = tk.PhotoImage(data=data)
            slot.configure(image=slot.img)
        self.info.configure(text=f"大津阈值 {z['t_otsu']}     亮纹理分位数 {z['t_texture']}"
                            f"     输出阈值 {z['threshold']}     裂缝像素 {z['mask'].sum():,}"
                            f"     面积占比 {z['mask'].mean():.2%}     显示缩放，计算使用原始尺寸")

    def open(self):
        name = filedialog.askopenfilename(title="选择表面图像",
                  filetypes=[("图像", "*.jpg *.jpeg *.png *.tif *.bmp"), ("全部文件", "*")])
        if name:
            try:
                self.show(name)
            except Exception as exc:
                messagebox.showerror("读图失败", str(exc))

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            try:
                save_png(path, self.images[4])
            except Exception as exc:
                messagebox.showerror("保存失败", str(exc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", nargs="?", type=Path)
    p.add_argument("--check", action="store_true", help="Initialize the viewer without showing a window")
    opts = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    app = tk.Tk()
    if opts.check:
        app.withdraw()
    viewer = Viewer(app, opts.image)
    if opts.check:
        app.update_idletasks()
        print("Ready", app.winfo_reqwidth(), app.winfo_reqheight(),
              "foreground", int((viewer.images[4] > 0).sum()))
        app.destroy()
    else:
        app.mainloop()
