import sys
from collections import deque
import cv2
import numpy as np

class CarFeatureMapper:
    def __init__(self, video_path: str, max_width: int = 800):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Erro ao abrir o arquivo de vídeo: '{video_path}'")
            
        self.orig_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.orig_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if self.orig_width > max_width:
            self.width = max_width
            self.height = int(self.orig_height * (max_width / self.orig_width))
        else:
            self.width = self.orig_width
            self.height = self.orig_height
            
        print(f"Mapeador de Alta Precisão Matemática iniciado: {self.width}x{self.height}")

        self.feature_params = dict(
            maxCorners=220,
            qualityLevel=0.25,
            minDistance=18,
            blockSize=7
        )
        
        self.lk_params = dict(
            winSize=(23, 23),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)
        )

        # Históricos e Variável de Suavização Exponencial (EMA)
        self.smooth_dx = 0.0
        self.alpha = 0.35  # Fator de suavização (quanto menor, mais suave; quanto maior, mais responsivo)
        self.graph_history = deque([0.0] * 180, maxlen=180)

        ret, self.old_frame = self.cap.read()
        if not ret:
            raise ValueError("O vídeo está vazio ou corrompido.")
            
        self.old_frame = cv2.resize(self.old_frame, (self.width, self.height))
        self.old_gray = cv2.cvtColor(self.old_frame, cv2.COLOR_BGR2GRAY)
        
        self.p0 = self._find_road_features(self.old_gray)
        self.track_mask = np.zeros_like(self.old_frame)

    def _find_road_features(self, gray_frame: np.ndarray, existing_points=None, max_to_add: int = 180):
        """Busca pontos de referência focando estritamente na zona útil da pista."""
        search_mask = np.zeros_like(gray_frame)
        top_y = int(self.height * 0.42)
        bottom_y = int(self.height * 0.88)
        search_mask[top_y:bottom_y, 0:self.width] = 255

        if existing_points is not None:
            for pt in existing_points:
                x, y = map(int, pt.ravel())
                cv2.circle(search_mask, (x, y), 20, 0, -1)

        params = self.feature_params.copy()
        params["maxCorners"] = max_to_add
        
        return cv2.goodFeaturesToTrack(gray_frame, mask=search_mask, **params)

    def _evaluate_course(self, total_tracked: int, moving_vectors: list, active_coords: list) -> tuple:
        """Aplica filtragem estatística robusta e Média Exponencial (EMA)."""
        if total_tracked < 12:
            self.graph_history.append(0.0)
            return "Aguardando referencias...", (180, 180, 180), self.smooth_dx

        if len(moving_vectors) < max(6, int(total_tracked * 0.22)):
            # Aplicação de amortecimento rumo ao zero quando o carro está parado/ancorado
            self.smooth_dx = (1.0 - self.alpha) * self.smooth_dx + self.alpha * 0.0
            self.graph_history.append(-self.smooth_dx)
            return "VEICULO PARADO (ANCORADO)", (255, 255, 100), self.smooth_dx

        # Separação por simetria espacial (Esquerda vs Direita) para cancelar bias de perspetiva
        left_dx = [v[0] for v, pt in zip(moving_vectors, active_coords) if pt[0] < self.width * 0.5]
        right_dx = [v[0] for v, pt in zip(moving_vectors, active_coords) if pt[0] >= self.width * 0.5]

        if len(left_dx) > 3 and len(right_dx) > 3:
            raw_dx = (float(np.median(left_dx)) + float(np.median(right_dx))) / 2.0
        else:
            raw_dx = float(np.median([v[0] for v in moving_vectors]))

        # Zona Morta Matemática (Deadzone rigorosa de +/- 0.8 px para eliminar micro-vibrações do motor)
        if abs(raw_dx) < 0.8:
            raw_dx = 0.0

        # Média Móvel Exponencial (EMA) para eliminar qualquer solavanco de frame
        self.smooth_dx = (1.0 - self.alpha) * self.smooth_dx + self.alpha * raw_dx
        self.graph_history.append(-self.smooth_dx)

        # Classificação de curso com limiares matemáticos estritos
        if self.smooth_dx > 2.2:
            return "CURVA ACENTUADA A ESQUERDA <<", (255, 100, 0), self.smooth_dx
        elif self.smooth_dx > 1.0:
            return "Desviando para Esquerda <", (255, 180, 0), self.smooth_dx
        elif self.smooth_dx < -2.2:
            return "CURVA ACENTUADA A DIREITA >>", (0, 80, 255), self.smooth_dx
        elif self.smooth_dx < -1.0:
            return "Desviando para Direita >", (0, 180, 255), self.smooth_dx
        else:
            return "CURSO ESTAVEL (EM FRENTE)", (0, 255, 0), self.smooth_dx

    def _render_dashboard(self, smooth_dx: float, active_points: list, course_color: tuple) -> np.ndarray:
        """Gera o painel secundário com o Túnel ADAS 3D e o Gráfico de Onda Matemático."""
        panel_w, panel_h = 750, 560
        canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        canvas[:] = (18, 22, 28)

        # 1. TÚNEL ADAS 3D
        cv2.putText(canvas, "PROJETOR DE TUNEL ADAS 3D", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 255), 1, cv2.LINE_AA)

        curve_offset = -smooth_dx * 32.0
        base_cx = panel_w // 2
        base_cy = 340
        num_rings = 8
        
        ring_centers = []
        ring_boxes = []

        for i in range(num_rings):
            t = i / float(num_rings - 1)
            cx = int(base_cx + curve_offset * (t ** 1.8))
            cy = int(base_cy - t * 210)
            rw = int(240 * (1.0 - t * 0.75))
            rh = int(130 * (1.0 - t * 0.75))
            
            ring_centers.append((cx, cy))
            ring_boxes.append((cx - rw, cy - rh, cx + rw, cy + rh))

        for i in range(num_rings - 1):
            x1_l, y1_t, x1_r, y1_b = ring_boxes[i]
            x2_l, y2_t, x2_r, y2_b = ring_boxes[i + 1]
            
            cv2.line(canvas, (x1_l, y1_b), (x2_l, y2_b), course_color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1_r, y1_b), (x2_r, y2_b), course_color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1_l, y1_t), (x2_l, y2_t), (60, 75, 90), 1, cv2.LINE_AA)
            cv2.line(canvas, (x1_r, y1_t), (x2_r, y2_t), (60, 75, 90), 1, cv2.LINE_AA)
            cv2.line(canvas, (ring_centers[i][0], y1_b), (ring_centers[i+1][0], y2_b), (255, 255, 255), 1, cv2.LINE_AA)

        for i, (xl, yt, xr, yb) in enumerate(ring_boxes):
            ring_col = course_color if i == 0 else (70, 90, 110)
            cv2.rectangle(canvas, (xl, yt), (xr, yb), ring_col, 1 if i > 0 else 2)

        for (px, py) in active_points:
            norm_x = px / float(self.width)
            norm_y = (py - self.height * 0.42) / (self.height * 0.46)
            norm_y = np.clip(norm_y, 0.0, 1.0)
            t_pt = 1.0 - norm_y
            
            tunnel_cx = base_cx + curve_offset * (t_pt ** 1.8)
            tunnel_rw = 240 * (1.0 - t_pt * 0.75)
            
            proj_x = int(tunnel_cx + (norm_x - 0.5) * 2.0 * tunnel_rw)
            proj_y = int((base_cy - t_pt * 210) + 15)
            
            cv2.circle(canvas, (proj_x, proj_y), 3, (0, 220, 255), -1)

        # 2. GRÁFICO DE TELEMETRIA
        graph_top = 390
        graph_bottom = 530
        graph_mid_y = (graph_top + graph_bottom) // 2
        graph_left = 40
        graph_right = panel_w - 40

        cv2.rectangle(canvas, (graph_left, graph_top), (graph_right, graph_bottom), (30, 36, 44), -1)
        cv2.rectangle(canvas, (graph_left, graph_top), (graph_right, graph_bottom), (70, 80, 95), 1)

        cv2.line(canvas, (graph_left, graph_mid_y), (graph_right, graph_mid_y), (100, 110, 120), 1)
        cv2.putText(canvas, "DIREITA", (10, graph_top + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1)
        cv2.putText(canvas, "RETA", (15, graph_mid_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(canvas, "ESQUERDA", (10, graph_bottom - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 180, 0), 1)

        pts = []
        num_samples = len(self.graph_history)
        graph_w = graph_right - graph_left
        scale_y = 12.0

        for idx, val in enumerate(self.graph_history):
            gx = int(graph_left + (idx / float(num_samples - 1)) * graph_w)
            gy = int(graph_mid_y - val * scale_y)
            gy = np.clip(gy, graph_top + 4, graph_bottom - 4)
            pts.append((gx, gy))

        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False, color=course_color, thickness=2, lineType=cv2.LINE_AA)

        cv2.putText(canvas, f"FLUXO X SUAVIZADO (EMA): {smooth_dx:.2f} px", (graph_left, graph_top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 200), 1, cv2.LINE_AA)

        return canvas

    def process_frame(self, frame: np.ndarray) -> tuple:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.track_mask = (self.track_mask * 0.85).astype(np.uint8)
        display_image = frame.copy()

        moving_vectors = []
        moving_coords = []
        active_coords = []

        if self.p0 is not None and len(self.p0) > 0:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray, self.p0, None, **self.lk_params)

            if p1 is not None:
                good_new = p1[st == 1]
                good_old = self.p0[st == 1]
                kept_points = []

                for new, old in zip(good_new, good_old):
                    a, b = map(int, new.ravel())
                    c, d = map(int, old.ravel())

                    if not (self.height * 0.42 <= b <= self.height * 0.88):
                        continue

                    dx = a - c
                    dy = b - d
                    dist = np.hypot(dx, dy)

                    if dist <= 32.0:
                        kept_points.append(new)
                        active_coords.append((a, b))

                        if dist >= 0.5:  # Limiar mínimo de deslocamento ótico
                            moving_vectors.append((dx, dy))
                            moving_coords.append((a, b))
                            self.track_mask = cv2.line(self.track_mask, (a, b), (c, d), (0, 255, 0), 2)
                            display_image = cv2.circle(display_image, (a, b), 3, (0, 0, 255), -1)
                        else:
                            display_image = cv2.circle(display_image, (a, b), 3, (255, 220, 0), -1)

                display_image = cv2.add(display_image, self.track_mask)

                if len(kept_points) > 0:
                    self.p0 = np.array(kept_points, dtype=np.float32).reshape(-1, 1, 2)
                else:
                    self.p0 = None

        total_tracked = len(active_coords)
        curso_texto, curso_cor, valor_dx = self._evaluate_course(total_tracked, moving_vectors, moving_coords)

        overlay = display_image.copy()
        cv2.rectangle(overlay, (10, 10), (510, 75), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_image, 0.4, 0, display_image)

        cv2.putText(display_image, curso_texto, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, curso_cor, 2)
        cv2.putText(display_image, f"Rastreados: {total_tracked} | Dinamicos: {len(moving_vectors)} | EMA X: {valor_dx:.2f}",
                    (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        current_count = len(self.p0) if self.p0 is not None else 0
        if current_count < 95:
            needed = 160 - current_count
            new_features = self._find_road_features(frame_gray, existing_points=self.p0, max_to_add=needed)
            if new_features is not None:
                if self.p0 is not None and len(self.p0) > 0:
                    self.p0 = np.vstack((self.p0, new_features))
                else:
                    self.p0 = new_features

        self.old_gray = frame_gray.copy()
        telemetry_panel = self._render_dashboard(valor_dx, active_coords, curso_cor)

        return display_image, telemetry_panel

    def run(self):
        print("Mapeador de Alta Precisão rodando... Pressione 'q' para sair.")
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (self.width, self.height))
            camera_view, telemetry_view = self.process_frame(frame)
            
            cv2.imshow('1. Camera & Pontos de Referencia', camera_view)
            cv2.imshow('2. Dashboard ADAS (Tunel 3D & Grafico)', telemetry_view)
            
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
                
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso correto: python car_mapper.py seu_video.mp4")
        sys.exit(1)
        
    try:
        mapper = CarFeatureMapper(sys.argv[1])
        mapper.run()
    except Exception as e:
        print(f"Erro: {e}")
