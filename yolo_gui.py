import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO


class YoloABTestApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO 复杂场景检测性能对比 (A/B Test)")
        self.root.geometry("1400x750")  # 稍微增加高度以容纳统计信息

        # ==========================================
        # 路径配置区：请替换为你本地真实存在的 .pt 路径
        # ==========================================
        self.BASELINE_MODEL_PATH = r"C:\GraduationProject\project\ultralytics\models\baseline.pt"
        self.OURS_MODEL_PATH = r"C:\GraduationProject\project\ultralytics\models\YOLOv8s_NWD_P2_ECA.pt"

        # 状态变量初始化
        self.model_baseline = None
        self.model_ours = None
        self.image_path = None
        self.cv_image_original = None

        self._setup_ui()
        self._initialize_models()

    def _setup_ui(self):
        """
        构建 UI 布局：顶部控制流与底部双排展示区
        """
        # 顶部控制面板
        control_frame = tk.Frame(self.root, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10)

        self.btn_load_image = tk.Button(control_frame, text="1. 选择测试图像", command=self.load_image, width=20)
        self.btn_load_image.pack(side=tk.LEFT, padx=10)

        self.btn_detect = tk.Button(control_frame, text="2. 执行双边检测", command=self.run_detection, width=20,
                                    state=tk.DISABLED)
        self.btn_detect.pack(side=tk.LEFT, padx=10)

        self.lbl_status = tk.Label(control_frame, text="状态: 系统初始化中...", fg="orange", font=("Arial", 10, "bold"))
        self.lbl_status.pack(side=tk.LEFT, padx=20)

        # 底部图像展示区 (划分为左右两个 Frame)
        display_frame = tk.Frame(self.root)
        display_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ---------------------------------------------------------
        # 左侧：Baseline 展示区
        # ---------------------------------------------------------
        self.frame_left = tk.Frame(display_frame, relief=tk.SUNKEN, borderwidth=2)
        self.frame_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        # 标题与统计信息容器
        header_left = tk.Frame(self.frame_left)
        header_left.pack(side=tk.TOP, fill=tk.X, pady=5)

        tk.Label(header_left, text="基线模型 (YOLOv8s)", font=("Arial", 12, "bold")).pack(side=tk.TOP)
        # 新增：目标数量统计标签
        self.lbl_count_baseline = tk.Label(header_left, text="检测目标数: 0", font=("Arial", 11), fg="red")
        self.lbl_count_baseline.pack(side=tk.TOP)

        self.lbl_image_baseline = tk.Label(self.frame_left, text="等待加载", bg="black", fg="white")
        self.lbl_image_baseline.pack(fill=tk.BOTH, expand=True)

        # ---------------------------------------------------------
        # 右侧：Ours 展示区
        # ---------------------------------------------------------
        self.frame_right = tk.Frame(display_frame, relief=tk.SUNKEN, borderwidth=2)
        self.frame_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        # 标题与统计信息容器
        header_right = tk.Frame(self.frame_right)
        header_right.pack(side=tk.TOP, fill=tk.X, pady=5)

        tk.Label(header_right, text="完全体模型 (NWD+P2+ECA)", font=("Arial", 12, "bold"), fg="blue").pack(side=tk.TOP)
        # 新增：目标数量统计标签
        self.lbl_count_ours = tk.Label(header_right, text="检测目标数: 0", font=("Arial", 11), fg="green")
        self.lbl_count_ours.pack(side=tk.TOP)

        self.lbl_image_ours = tk.Label(self.frame_right, text="等待加载", bg="black", fg="white")
        self.lbl_image_ours.pack(fill=tk.BOTH, expand=True)

    def _initialize_models(self):
        """
        程序启动时静默加载双模型权重
        """
        if not os.path.exists(self.BASELINE_MODEL_PATH) or not os.path.exists(self.OURS_MODEL_PATH):
            err_msg = "权重文件路径错误，请检查代码头部的绝对路径配置。"
            self.lbl_status.config(text="状态: 模型加载失败", fg="red")
            messagebox.showerror("致命错误", err_msg)
            return

        try:
            self.model_baseline = YOLO(self.BASELINE_MODEL_PATH)
            self.model_ours = YOLO(self.OURS_MODEL_PATH)
            self.lbl_status.config(text="状态: 双模型底层权重加载完毕，请选择图像", fg="green")
        except Exception as e:
            self.lbl_status.config(text="状态: 张量引擎初始化失败", fg="red")
            messagebox.showerror("错误", f"模型加载异常:\n{str(e)}")

    def load_image(self):
        """
        加载图像并同步显示到左右两侧作为初始状态
        """
        file_path = filedialog.askopenfilename(
            title="选择测试图像",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.image_path = file_path
            self.cv_image_original = cv2.imread(self.image_path)

            # 清除之前的检测结果，展示原图
            self.display_image(self.cv_image_original, self.lbl_image_baseline, self.frame_left)
            self.display_image(self.cv_image_original, self.lbl_image_ours, self.frame_right)

            # 重置计数器
            self.lbl_count_baseline.config(text="检测目标数: 等待推理")
            self.lbl_count_ours.config(text="检测目标数: 等待推理")

            self.btn_detect.config(state=tk.NORMAL)
            self.lbl_status.config(text="状态: 图像已加载，等待推理", fg="blue")

    def run_detection(self):
        """
        执行双边前向推理，提取目标数量并渲染拓扑边界框
        """
        if not self.model_baseline or not self.model_ours or not self.image_path:
            return

        try:
            self.lbl_status.config(text="状态: 张量推理中...", fg="orange")
            self.root.update()

            # ---------------------------------------------------------
            # Baseline 独立推理与数据提取
            # ---------------------------------------------------------
            results_baseline = self.model_baseline(self.image_path, verbose=False)
            annotated_baseline = results_baseline[0].plot()
            # 获取检测到的目标数量 (boxes 对象的长度)
            count_baseline = len(results_baseline[0].boxes)
            self.lbl_count_baseline.config(text=f"检测目标数: {count_baseline}")

            # ---------------------------------------------------------
            # Ours 独立推理与数据提取
            # ---------------------------------------------------------
            results_ours = self.model_ours(self.image_path, verbose=False)
            annotated_ours = results_ours[0].plot()
            # 获取检测到的目标数量
            count_ours = len(results_ours[0].boxes)
            self.lbl_count_ours.config(text=f"检测目标数: {count_ours}")

            # 并行渲染到 GUI
            self.display_image(annotated_baseline, self.lbl_image_baseline, self.frame_left)
            self.display_image(annotated_ours, self.lbl_image_ours, self.frame_right)

            self.lbl_status.config(text="状态: 双边推理与渲染完成", fg="green")
        except Exception as e:
            messagebox.showerror("推理异常", f"检测流中断:\n{str(e)}")
            self.lbl_status.config(text="状态: 推理失败", fg="red")

    def display_image(self, cv_img, target_label, parent_frame):
        """
        处理 OpenCV 矩阵并自适应目标画幅的尺寸进行抗锯齿缩放
        """
        if cv_img is None:
            return

        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # 动态获取父级 Frame 的物理尺寸以实现响应式布局
        canvas_width = parent_frame.winfo_width()
        # 减去头部区域(标题+计数器)的高度，预留约 60 像素
        canvas_height = parent_frame.winfo_height() - 60

        if canvas_width < 10 or canvas_height < 10:
            canvas_width, canvas_height = 600, 500

        img_width, img_height = pil_image.size
        ratio = min(canvas_width / img_width, canvas_height / img_height)
        new_size = (int(img_width * ratio), int(img_height * ratio))

        resized_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)

        # 将图像对象绑定到 label 以防止 Python 垃圾回收机制销毁内存
        tk_image = ImageTk.PhotoImage(resized_image)
        target_label.config(image=tk_image, text="")
        target_label.image = tk_image


if __name__ == "__main__":
    root = tk.Tk()
    app = YoloABTestApp(root)
    root.mainloop()