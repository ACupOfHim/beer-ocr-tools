"""
像素级点阵字符画板 — 手工还原标准喷码字体
- 32×32 网格，左键画点，右键擦除
- 下拉菜单选字符（0-9, A, B, C, E, F, -）
- 自动保存到 templates/ 目录
"""
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2, os

CELL_SIZE = 20
GRID = 32
COLORS = {'bg': '#f0f0f0', 'dot': '#000000', 'grid': '#d0d0d0', 'cross': '#ff6666'}

class PixelCanvas:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title('点阵字符画板')
        self.root.resizable(False, False)
        
        self.chars = list('0123456789ABCDEF-')
        self.grid = np.ones((GRID, GRID), dtype=np.uint8) * 255
        self.drawing = False
        self.last_pos = None
        
        os.makedirs('templates', exist_ok=True)
        
        self._build_ui()
        self._load_current()
        self.root.mainloop()
    
    def _build_ui(self):
        # 顶部：字符选择 + 操作按钮
        top = tk.Frame(self.root)
        top.pack(pady=8)
        
        tk.Label(top, text='字符：', font=('Arial', 12)).pack(side=tk.LEFT)
        self.char_var = tk.StringVar()
        self.char_menu = ttk.Combobox(top, textvariable=self.char_var, values=self.chars,
                                       state='readonly', width=4, font=('Arial', 14))
        self.char_menu.pack(side=tk.LEFT, padx=5)
        self.char_menu.bind('<<ComboboxSelected>>', lambda e: self._load_current())
        self.char_menu.current(0)
        
        tk.Button(top, text='💾 保存', command=self._save, font=('Arial', 10), bg='#4CAF50', fg='white').pack(side=tk.LEFT, padx=5)
        tk.Button(top, text='🗑 清空', command=self._clear, font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text='→ 下一个', command=self._next, font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        
        # 画布
        canvas_frame = tk.Frame(self.root, bd=2, relief=tk.SUNKEN)
        canvas_frame.pack(padx=10, pady=5)
        
        self.canvas = tk.Canvas(canvas_frame, width=GRID*CELL_SIZE, height=GRID*CELL_SIZE, bg=COLORS['bg'])
        self.canvas.pack()
        
        # 鼠标事件
        self.canvas.bind('<Button-1>', lambda e: self._paint(e, 0))    # 左键画点
        self.canvas.bind('<Button-3>', lambda e: self._paint(e, 255))  # 右键擦除
        self.canvas.bind('<B1-Motion>', lambda e: self._drag(e, 0))
        self.canvas.bind('<B3-Motion>', lambda e: self._drag(e, 255))
        self.canvas.bind('<ButtonRelease-1>', lambda e: self._end_drag())
        self.canvas.bind('<ButtonRelease-3>', lambda e: self._end_drag())
        
        # 键盘快捷键
        self.root.bind('<s>', lambda e: self._save())
        self.root.bind('<n>', lambda e: self._next())
        self.root.bind('<c>', lambda e: self._clear())
        self.root.bind('<Left>', lambda e: self._prev())
        self.root.bind('<Right>', lambda e: self._next())
        self.root.bind('<Control-z>', lambda e: self._undo())
        
        # 底部状态栏
        self.status = tk.Label(self.root, text='左键=画点  右键=擦除  S=保存  N=下一个  C=清空', 
                               font=('Arial', 9), fg='gray')
        self.status.pack(pady=4)
        
        self._redraw()
    
    def _grid_to_canvas(self, gx, gy):
        return gx * CELL_SIZE + CELL_SIZE//2, gy * CELL_SIZE + CELL_SIZE//2
    
    def _canvas_to_grid(self, cx, cy):
        return cx // CELL_SIZE, cy // CELL_SIZE
    
    def _paint(self, event, val):
        gx, gy = self._canvas_to_grid(event.x, event.y)
        if 0 <= gx < GRID and 0 <= gy < GRID:
            self.grid[gy, gx] = val
            self._draw_cell(gx, gy)
            self.drawing = True
    
    def _drag(self, event, val):
        gx, gy = self._canvas_to_grid(event.x, event.y)
        if 0 <= gx < GRID and 0 <= gy < GRID:
            self.grid[gy, gx] = val
            self._draw_cell(gx, gy)
    
    def _end_drag(self):
        self.drawing = False
    
    def _draw_cell(self, gx, gy):
        x1, y1 = gx*CELL_SIZE, gy*CELL_SIZE
        x2, y2 = x1+CELL_SIZE, y1+CELL_SIZE
        color = COLORS['dot'] if self.grid[gy, gx] < 128 else COLORS['bg']
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=COLORS['grid'], width=1)
    
    def _redraw(self):
        self.canvas.delete('all')
        # 网格
        for y in range(GRID):
            for x in range(GRID):
                color = COLORS['dot'] if self.grid[y, x] < 128 else COLORS['bg']
                self.canvas.create_rectangle(x*CELL_SIZE, y*CELL_SIZE, 
                                            (x+1)*CELL_SIZE, (y+1)*CELL_SIZE,
                                            fill=color, outline=COLORS['grid'], width=1)
        # 十字参考线
        cx, cy = GRID//2, GRID//2
        self.canvas.create_line(0, cy*CELL_SIZE, GRID*CELL_SIZE, cy*CELL_SIZE, 
                                fill=COLORS['cross'], dash=(4,4), width=1)
        self.canvas.create_line(cx*CELL_SIZE, 0, cx*CELL_SIZE, GRID*CELL_SIZE, 
                                fill=COLORS['cross'], dash=(4,4), width=1)
    
    def _load_current(self):
        ch = self.char_var.get()
        fp = f'templates/{ch}.png'
        if os.path.exists(fp):
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.grid = cv2.resize(img, (GRID, GRID))
                _, self.grid = cv2.threshold(self.grid, 128, 255, cv2.THRESH_BINARY)
                self._redraw()
                self.status.config(text=f'已加载 {ch} 的已有模板')
                return
        self._clear()
        self.status.config(text=f'新建 {ch} 模板，请开始绘制')
    
    def _save(self):
        ch = self.char_var.get()
        fp = f'templates/{ch}.png'
        cv2.imwrite(fp, self.grid)
        self.status.config(text=f'✅ 已保存 templates/{ch}.png')
    
    def _clear(self):
        self.grid = np.ones((GRID, GRID), dtype=np.uint8) * 255
        self._redraw()
        self.status.config(text=f'已清空 {self.char_var.get()}')
    
    def _next(self):
        self._save()
        idx = self.chars.index(self.char_var.get())
        self.char_var.set(self.chars[(idx + 1) % len(self.chars)])
        self._load_current()
    
    def _prev(self):
        self._save()
        idx = self.chars.index(self.char_var.get())
        self.char_var.set(self.chars[(idx - 1) % len(self.chars)])
        self._load_current()
    
    def _undo(self):
        pass  # 简化版本不实现撤销

if __name__ == '__main__':
    PixelCanvas()
