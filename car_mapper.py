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

        print(f"Mapeador de Pista + Telemetria iniciado: {self.width}x{self.height}")

        # Parâmetros otimizados para textura de asfalto e faixas
        self.feature_params = dict(
            maxCorners=220,
            qualityLevel=0.18,   # Sensível o suficiente para texturas sutis do asfalto
            minDistance=16,
            blockSize=7,
            useHarrisDetector=False
        )

        # Optical Flow mais preciso para rastreamento contínuo
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
        )

        # Define o trapézio da pista (ignora calçadas/árvores nas bordas superiores)
        self.roi_top_y = int(self.height * 0.45)
        self.roi_bottom_y = int(self.height * 0.90)
        self.roi_polygon = np.array([[
            (int(self.width * 0.05), self.roi_bottom_y),
            (int(self.width * 0.30), self.roi_top_y),
            (int(self.width * 0.70), self.roi_top_y),
            (int(self.width * 0.95), self.roi_bottom_y)
        ]], dtype=np.int32)

        self.roi_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask, self.roi_polygon, 255)

        # Histórico curto para suavizar leitura instantânea sem atraso perceptível
        self.turn_history = deque(maxlen=8)
        self.speed_history = deque(maxlen=8)
        # Histórico longo (180 frames) para o gráfico
        self.graph_history = deque([0.0] * 180, maxlen=180)

        ret, self.old_frame = self.cap.read()
        if not ret:
            raise ValueError("O vídeo está vazio ou corrompido.")

        self.vanishing_x = self.width * 0.5
        self.vanishing_y = self.height * 0.35

        self.old_frame = cv2.resize(self.old_frame, (self.width, self.height))
        self.old_gray = cv2.cvtColor(self.old_frame, cv2.COLOR_BGR2GRAY)

        self.p0 = self._find_road_features(self.old_gray)
        self.track_mask = np.zeros_like(self.old_frame)

    def _preprocess_gray(self, frame: np.ndarray) -> np.ndarray:
        """Converte para escala de cinza e melhora o contraste local do asfalto (CLAHE)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _is_inside_roi(self, x: int, y: int) -> bool:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.roi_mask[y, x] > 0
        return False

    def _find_road_features(self, gray_frame: np.ndarray, existing_points=None, max_to_add: int = 200):
        """Busca pontos de referência apenas dentro do trapézio da pista e longe dos pontos atuais."""
        search_mask = self.roi_mask.copy()

        if existing_points is not None:
            for pt in existing_points:
                x, y = int(round(pt[0][0])), int(round(pt[0][1]))
                cv2.circle(search_mask, (x, y), 16, 0, -1)

        params = self.feature_params.copy()
        params["maxCorners"] = max_to_add

        return cv2.goodFeaturesToTrack(gray_frame, mask=search_mask, **params)

    def _filter_outliers(self, vectors: list) -> list:
        """Remove vetores anômalos (ex.: carros cruzando) usando Desvio Absoluto Mediano (MAD)."""
        if len(vectors) < 6:
            return vectors

        norm_dxs = np.array([v[0] for v in vectors])
        med_dx = np.median(norm_dxs)
        mad = np.median(np.abs(norm_dxs - med_dx)) + 1e-4

        # Mantém apenas vetores consistentes com o movimento global da pista
        filtered = [v for v in vectors if abs(v[0] - med_dx) <= max(1.2, 3.0 * mad)]
        return filtered if len(filtered) >= 4 else vectors

    def _evaluate_course(self, total_tracked: int, moving_vectors: list) -> tuple:
        """
        Calcula a direção com convenção unificada:
        turn_rate > 0  => Curva para a DIREITA (pontos na tela vão para a esquerda, dx < 0)
        turn_rate < 0  => Curva para a ESQUERDA (pontos na tela vão para a direita, dx > 0)
        """
        if total_tracked < 10:
            self.graph_history.append(0.0)
            return "Aguardando referencias...", (180, 180, 180), 0.0

        # Veículo parado / sem deslocamento relevante
        if len(moving_vectors) < max(5, int(total_tracked * 0.25)):
            self.turn_history.append(0.0)
            self.speed_history.append(0.0)
            smooth_turn = float(np.mean(self.turn_history))
            self.graph_history.append(smooth_turn)
            return "VEICULO PARADO (ANCORADO)", (255, 255, 100), smooth_turn

        clean_vectors = self._filter_outliers(moving_vectors)

        # v = (normalized_dx, dy)
        # Invertemos o sinal de dx para que DIREITA seja positivo (+) e ESQUERDA negativo (-)
        median_turn = float(-np.median([v[0] for v in clean_vectors]))
        median_dy = float(np.median([v[1] for v in clean_vectors]))

        self.turn_history.append(median_turn)
        self.speed_history.append(max(0.0, median_dy))

        smooth_turn = float(np.mean(self.turn_history))
        self.graph_history.append(smooth_turn)

        # Classificação calibrada para fluxo normalizado pela perspectiva
        if smooth_turn > 2.4:
            return "CURVA ACENTUADA A DIREITA >>", (0, 80, 255), smooth_turn
        elif smooth_turn > 1.0:
            return "Curva suave a Direita >", (0, 180, 255), smooth_turn
        elif smooth_turn < -2.4:
            return "<< CURVA ACENTUADA A ESQUERDA", (255, 100, 0), smooth_turn
        elif smooth_turn < -1.0:
            return "< Curva suave a Esquerda", (255, 180, 0), smooth_turn
        else:
            return "CURSO ESTAVEL (EM FRENTE)", (0, 255, 0), smooth_turn

    def _render_telemetry(self, smooth_turn: float, active_points: list, course_color: tuple) -> np.ndarray:
        """Gera o painel limpo e centralizado com o Túnel de Curso e o Gráfico de Direção."""
        panel_w, panel_h = 720, 560
        canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        canvas[:] = (18, 22, 28)

        # --- PARTE 1: TÚNEL DE PROJEÇÃO DO CURSO ---
        cv2.putText(canvas, "PROJETOR DE CURSO & RADAR DE PISTA", (25, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 255), 1, cv2.LINE_AA)

        # smooth_turn > 0 dobra o túnel para a direita; < 0 para a esquerda
        curve_offset = smooth_turn * 42.0

        base_cx = panel_w // 2
        base_cy = 350
        num_rings = 9

        ring_centers = []
        ring_boxes = []

        for i in range(num_rings):
            t = i / float(num_rings - 1)
            cx = int(base_cx + curve_offset * (t ** 1.8))
            cy = int(base_cy - t * 225)

            rw = int(280 * (1.0 - t * 0.78))
            rh = int(145 * (1.0 - t * 0.78))

            ring_centers.append((cx, cy))
            ring_boxes.append((cx - rw, cy - rh, cx + rw, cy + rh))

        for i in range(num_rings - 1):
            x1_l, y1_t, x1_r, y1_b = ring_boxes[i]
            x2_l, y2_t, x2_r, y2_b = ring_boxes[i + 1]

            # Bordas do chão da pista
            cv2.line(canvas, (x1_l, y1_b), (x2_l, y2_b), course_color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1_r, y1_b), (x2_r, y2_b), course_color, 2, cv2.LINE_AA)

            # Teto sutil do túnel
            cv2.line(canvas, (x1_l, y1_t), (x2_l, y2_t), (55, 70, 85), 1, cv2.LINE_AA)
            cv2.line(canvas, (x1_r, y1_t), (x2_r, y2_t), (55, 70, 85), 1, cv2.LINE_AA)

            # Linha guia central
            cv2.line(canvas, (ring_centers[i][0], y1_b), (ring_centers[i + 1][0], y2_b), (255, 255, 255), 1, cv2.LINE_AA)

        for i, (xl, yt, xr, yb) in enumerate(ring_boxes):
            ring_col = course_color if i == 0 else (65, 85, 105)
            cv2.rectangle(canvas, (xl, yt), (xr, yb), ring_col, 2 if i == 0 else 1)

        # Projeta os pontos reais rastreados dentro do túnel
        roi_span_y = max(1.0, float(self.roi_bottom_y - self.roi_top_y))
        for (px, py) in active_points:
            norm_x = px / float(self.width)
            norm_y = np.clip((py - self.roi_top_y) / roi_span_y, 0.0, 1.0)
            t_pt = 1.0 - norm_y

            tunnel_cx = base_cx + curve_offset * (t_pt ** 1.8)
            tunnel_rw = 280 * (1.0 - t_pt * 0.78)

            proj_x = int(tunnel_cx + (norm_x - 0.5) * 2.0 * tunnel_rw)
            proj_y = int((base_cy - t_pt * 225) + 12)

            cv2.circle(canvas, (proj_x, proj_y), 3, (0, 220, 255), -1)

        # --- PARTE 2: GRÁFICO DE TELEMETRIA DE DIREÇÃO ---
        graph_top = 395
        graph_bottom = 535
        graph_mid_y = (graph_top + graph_bottom) // 2
        graph_left = 48
        graph_right = panel_w - 30

        cv2.rectangle(canvas, (graph_left, graph_top), (graph_right, graph_bottom), (28, 34, 42), -1)
        cv2.rectangle(canvas, (graph_left, graph_top), (graph_right, graph_bottom), (70, 80, 95), 1)

        cv2.line(canvas, (graph_left, graph_mid_y), (graph_right, graph_mid_y), (100, 110, 120), 1)
        cv2.putText(canvas, "DIR", (10, graph_top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1)
        cv2.putText(canvas, "0", (20, graph_mid_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)
        cv2.putText(canvas, "ESQ", (10, graph_bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 180, 0), 1)

        pts = []
        num_samples = len(self.graph_history)
        graph_w = graph_right - graph_left
        scale_y = 14.0

        for idx, val in enumerate(self.graph_history):
            gx = int(graph_left + (idx / float(num_samples - 1)) * graph_w)
            gy = int(graph_mid_y - val * scale_y)
            gy = int(np.clip(gy, graph_top + 4, graph_bottom - 4))
            pts.append((gx, gy))

        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False,
                          color=course_color, thickness=2, lineType=cv2.LINE_AA)

        cv2.putText(canvas, "HISTORICO DE DIRECAO (TEMPO REAL)", (graph_left, graph_top - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 200), 1, cv2.LINE_AA)

        return canvas

    def process_frame(self, frame: np.ndarray) -> tuple:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.track_mask = (self.track_mask * 0.82).astype(np.uint8)
        display_image = frame.copy()

        # Desenha discretamente o trapézio da área monitorada na câmera
        cv2.polylines(display_image, self.roi_polygon, isClosed=True, color=(80, 110, 130), thickness=1)

        moving_vectors = []
        active_coords = []
        roi_span_y = max(1.0, float(self.roi_bottom_y - self.roi_top_y))

        if self.p0 is not None and len(self.p0) > 0:
            # 1. Rastreio Forward (frame anterior -> atual)
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray, self.p0, None, **self.lk_params)
            # 2. Rastreio Backward (frame atual -> anterior) para eliminar pontos falsos
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(frame_gray, self.old_gray, p1, None, **self.lk_params)

            if p1 is not None and p0_back is not None:
                fb_error = np.linalg.norm(self.p0 - p0_back, axis=2).ravel()
                valid_mask = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_error < 1.5)

                good_new = p1[valid_mask]
                good_old = self.p0[valid_mask]
                kept_points = []

                for new, old in zip(good_new, good_old):
                    x1, y1 = float(new[0][0]), float(new[0][1])
                    x0, y0 = float(old[0][0]), float(old[0][1])

                    # Mantém apenas pontos dentro do trapézio da pista
                    if not self._is_inside_roi(int(round(x1)), int(round(y1))):
                        continue

                    dx = float(x1 - x0)
                    dy = float(y1 - y0)
                    dist = np.hypot(dx, dy)

                    if dist <= 32.0:
                        kept_points.append(new)
                        active_coords.append((x1, y1))

                        ix1, iy1 = int(round(x1)), int(round(y1))
                        ix0, iy0 = int(round(x0)), int(round(y0))

                        if dist >= 0.35:
                            # Normaliza dx pela profundidade na pista (pontos perto do fundo pesam mais)
                            y_from_horizon = max(25.0, y0 - self.vanishing_y)
                            expected_forward_dx = max(0.0, dy) * ((x0 - self.vanishing_x) / y_from_horizon)
                            pure_lateral_dx = dx - expected_forward_dx

                            moving_vectors.append((pure_lateral_dx, dy))
                            self.track_mask = cv2.line(self.track_mask, (ix1, iy1), (ix0, iy0), (0, 255, 0), 2)
                            cv2.circle(display_image, (ix1, iy1), 3, (0, 0, 255), -1)
                        else:
                            cv2.circle(display_image, (ix1, iy1), 3, (255, 220, 0), -1)

                display_image = cv2.add(display_image, self.track_mask)

                if len(kept_points) > 0:
                    self.p0 = np.array(kept_points, dtype=np.float32).reshape(-1, 1, 2)
                else:
                    self.p0 = None

        total_tracked = len(active_coords)
        curso_texto, curso_cor, valor_curva = self._evaluate_course(total_tracked, moving_vectors)

        # HUD na janela da câmera
        overlay = display_image.copy()
        cv2.rectangle(overlay, (10, 10), (520, 75), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_image, 0.4, 0, display_image)

        cv2.putText(display_image, curso_texto, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, curso_cor, 2)
        cv2.putText(
            display_image,
            f"Pontos: {total_tracked} | Ativos: {len(moving_vectors)} | Indice Curva: {valor_curva:+.2f}",
            (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1
        )

        # Reposição inteligente de pontos quando cair abaixo de 110
        current_count = len(self.p0) if self.p0 is not None else 0
        if current_count < 110:
            needed = 180 - current_count
            new_features = self._find_road_features(frame_gray, existing_points=self.p0, max_to_add=needed)
            if new_features is not None:
                if self.p0 is not None and len(self.p0) > 0:
                    self.p0 = np.vstack((self.p0, new_features))
                else:
                    self.p0 = new_features

        self.old_gray = frame_gray.copy()
        telemetry_panel = self._render_telemetry(valor_curva, active_coords, curso_cor)

        return display_image, telemetry_panel

    def run(self):
        print("Mapeador e Telemetria rodando... Pressione 'q' para sair.")
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (self.width, self.height))
            camera_view, telemetry_view = self.process_frame(frame)

            cv2.imshow('1. Camera & Pontos de Referencia', camera_view)
            cv2.imshow('2. Tunel de Curso & Grafico de Direcao', telemetry_view)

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
