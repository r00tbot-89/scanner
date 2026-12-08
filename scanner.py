import sys
import cv2
import numpy as np
from typing import Optional, Dict, Any

class VideoObjectScanner:
    def __init__(self, video_path: str, max_width: int = 800):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Erro ao abrir o arquivo de vídeo: '{video_path}'")
            
        # Lê as dimensões reais do vídeo
        self.orig_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.orig_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Define uma largura máxima para o processamento não ficar lento em vídeos 4K/1080p,
        # mas calcula a altura proporcionalmente para NÃO distorcer o vídeo.
        if self.orig_width > max_width:
            self.width = max_width
            self.height = int(self.orig_height * (max_width / self.orig_width))
        else:
            self.width = self.orig_width
            self.height = self.orig_height

        # isola o que se move e ignora o fundo estático (céu, paredes, etc.)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
            
        print(f"Resolução original: {self.orig_width}x{self.orig_height}")
        print(f"Resolução de processamento proporcional: {self.width}x{self.height}")

        # Parâmetros de visão computacional
        self.feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.color = np.random.randint(0, 255, (100, 3))
        
        # Inicializa o primeiro frame
        ret, self.old_frame = self.cap.read()
        if not ret:
            raise ValueError("O arquivo de vídeo está vazio ou corrompido.")
            
        self.old_frame = cv2.resize(self.old_frame, (self.width, self.height))
        self.old_gray = cv2.cvtColor(self.old_frame, cv2.COLOR_BGR2GRAY)
        self.p0 = cv2.goodFeaturesToTrack(self.old_gray, mask=None, **self.feature_params)
        self.mask = np.zeros_like(self.old_frame)

    def _classify_shape(self, cnt: np.ndarray) -> str:
        """Identifica a forma geometrica aproximada pelo numero de vertices e circulidade"""
        peri = cv2.arcLength(cnt, True)
        # aproxima o contorno para um poligono mais simples
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        vertices = len(approx)

        if vertices == 3:
            return "Triangulo"
        if vertices == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            return "Quadrado" if 0.90 <= aspect_ratio <= 1.10 else "Retangulo"
        elif vertices == 5:
            return "Pentagono"
        else:
            # verifica circularidade: 4 * pi * area / Perimetro^2 (1.0 == circulo perfeito)
            area = cv2.contourArea(cnt)
            if peri == 0:
                return "Irregular"
            circularity = 4 * np.pi * (area / (peri * peri))
            return "Circular/Esferico" if circularity > 0.70 else "Poligono Complexo"

    def _calculate_importance(self, eq_diameter: float, solidity: float, aspect_ratio: float, shape: str) -> Dict[str, Any]:
        """Calcula o score de importancia com base no tamanho, espessura/solidez e forma."""
        score = 0

        # 1. peso pelo tamanho (relativo a largura do video)
        size_ratio = eq_diameter / self.width
        if size_ratio > 0.25:
            score += 40
        elif size_ratio > 0.12:
            score += 25
        else:
            score += 10

        # 2. Peso pela Espessura e Solidez (objetos mais "encorpados" e menos finos)
        thickness_factor = min(aspect_ratio, 1.0 / aspect_ratio) # 1.0 = espessura uniforme, perto de 0 = muito fino
        if thickness_factor > 0.5 and solidity > 0.80:
            score += 36
        elif thickness_factor > 0.3 and solidity > 0.70:
            score += 20
        else:
            score += 10

        # 3. peso pela forma geometrica
        if shape in ["Circular/Esferico", "Quadrado", "Retangulo"]:
            score += 25
        elif shape in ["Triangulo", "Pentagono"]:
            score += 15
        else:
            score += 5

        # classificacao final (Cor BGR, Espessura da linha da caixa, Rotulo)
        if score >= 75:
            return {"level": "ALTA", "score": score, "color": (0, 0, 255), "thickness": 3}      # Vermelho
        elif score >= 45:
            return {"level": "MEDIA", "score": score, "color": (0, 215, 255), "thickness": 2}   # Amarelo/Ouro
        else:
            return {"level": "BAIXA", "score": score, "color": (255, 200, 0), "thickness": 1}   # Ciano

    def _analyze_geometry(self, cnt: np.ndarray) -> Optional[Dict[str, Any]]:
        """Filtra e extrai propriedades geometricas de relevancia do contorno"""
        area = cv2.contourArea(cnt)

        # 1. filtro de diametro equivalente (ignora ruidos minusculos e fundos)
        eq_diameter = np.sqrt(4 * area / np.pi)
        if not (25 < eq_diameter < (self.width * 0.65)):
            return None

        # 2. filtro de solidez (separa objetos compactos de manchas difusas como nuvens/ceu)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return None

        # Objetos estruturados costumam ter solidez acima de 0.65
        solidity = float(area) / hull_area
        if solidity < 0.65:
            return None

        # 3. filtro de proporcao (evita linhas de horizonte ou bordas da tela)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)
        if aspect_ratio > 6.0 or aspect_ratio < 0.15:
            return None

        shape = self._classify_shape(cnt)
        importance = self._calculate_importance(eq_diameter, solidity, aspect_ratio, shape)

        return {
            "bbox": (x, y, w, h),
            "shape": shape,
            "diameter": int(eq_diameter),
            "importance": importance
            }
    def _draw_scanner_box(self, img: np.ndarray, bbox: tuple, importance: Dict[str, Any], label_text: str):
        """Desenha a caixa clássica de scanner (cantoneiras HUD + mira central)."""
        # Força a conversão de todos os valores da bbox e espessura para int nativo do Python
        x, y, w, h = map(int, bbox)
        color = importance["color"]
        t = int(importance["thickness"])

        # Tamanho da cantoneira proporcional ao tamanho da caixa
        corner_len = max(10, int(min(w, h) * 0.22))

        # Cantoneira Superior Esquerda
        cv2.line(img, (x, y), (x + corner_len, y), color, t)
        cv2.line(img, (x, y), (x, y + corner_len), color, t)

        # Cantoneira Superior Direita
        cv2.line(img, (x + w, y), (x + w - corner_len, y), color, t)
        cv2.line(img, (x + w, y), (x + w, y + corner_len), color, t)

        # Cantoneira Inferior Esquerda
        cv2.line(img, (x, y + h), (x + corner_len, y + h), color, t)
        cv2.line(img, (x, y + h), (x, y + h - corner_len), color, t)

        # Cantoneira Inferior Direita
        cv2.line(img, (x + w, y + h), (x + w - corner_len, y + h), color, t)
        cv2.line(img, (x + w, y + h), (x + w, y + h - corner_len), color, t)

        # Mira central discreta
        cx, cy = x + w // 2, y + h // 2
        cv2.line(img, (cx - 4, cy), (cx + 4, cy), color, 1)
        cv2.line(img, (cx, cy - 4), (cx, cy + 4), color, 1)

        # Tarja superior com texto de prioridade
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, 1)

        ty = max(int(text_h + 6), int(y - 6))
        cv2.rectangle(img, (x, ty - text_h - 4), (x + text_w + 6, ty + 2), color, -1)
        cv2.putText(img, label_text, (x + 3, ty - 2), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    def _process_optical_flow(self, frame: np.ndarray, frame_gray: np.ndarray) -> np.ndarray:
        """Calcula o fluxo óptico e desenha o rastro dos pontos."""
        img = frame.copy()

        # efeito de desvanecimento (fade out) para mascara do rastro para nao poluir a tela
        self.mask = (self.mask * 0.92).astype(np.uint8)
        
        if self.p0 is not None and len(self.p0) > 0:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray, self.p0, None, **self.lk_params)
            
            if p1 is not None:
                good_new = p1[st == 1]
                good_old = self.p0[st == 1]

                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = map(int, new.ravel())
                    c, d = map(int, old.ravel())
                    self.mask = cv2.line(self.mask, (a, b), (c, d), self.color[i].tolist(), 2)
                    img = cv2.circle(img, (a, b), 5, self.color[i].tolist(), -1)

                img = cv2.add(img, self.mask)
                self.p0 = good_new.reshape(-1, 1, 2)

        # se os pontos forem muito poucos, recarrega novos pontos de interesse
        if self.p0 is None or len(self.p0) < 15:
            self.p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
            
        return img

    def _process_contours_and_boxes(self, img: np.ndarray, frame_gray: np.ndarray) -> np.ndarray:
        """Detecta contornos e desenha as Bounding Boxes nos objetos."""
        # suavizacao para remover textura fina (como asfalto, grama ou nuvens)
        blurred = cv2.GaussianBlur(frame_gray, (7, 7), 0)

        # aplicacao opcional do subtrator de fundo para focar em objetos em movimento
        fg_mask = self.bg_subtractor.apply(blurred)
        _, fg_mask = cv2.threshold(fg_mask, 50, 255, cv2.THRESH_BINARY)

        # canny automatico baseado na mediana de brilho do frame
        median_val = np.median(blurred)
        lower = int(max(0, 0.66 * median_val))
        upper = int(min(255, 1.33 * median_val))
        edges = cv2.Canny(blurred, lower, upper)

        # combina as bordas com a mascara de movimento para reduzir falsos possitivos
        edges = cv2.bitwise_and(edges, edges, mask=fg_mask)

        # fecha pequenas falhas nas bordas para formar poligonos fechados
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = self.width * self.height

        for cnt in contours:
            metrics = self._analyze_geometry(cnt)
            if metrics is not None:
                imp = metrics["importance"]
                # formato de etiqueta exibindo o tipo e o score gerado pela importancia
                label = f"{metrics['shape']} [{imp['level']}] ({imp['score']}pts)"

                # chamando o desenho estilo HUB em vez de caixa simples antiga
                self._draw_scanner_box(img, metrics["bbox"], imp, label)

        return img

    def run(self):
        """Executa o loop principal de processamento do vídeo."""
        print("Processando vídeo... Pressione 'q' na janela para sair.")

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            # Redimensiona mantendo a proporção correta calculada no __init__
            frame = cv2.resize(frame, (self.width, self.height))
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            img = self._process_optical_flow(frame, frame_gray)
            img = self._process_contours_and_boxes(img, frame_gray)

            self.old_gray = frame_gray.copy()

            cv2.imshow('Scanner POO - Proporção Real', img)

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print("Processamento finalizado.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso correto: python scanner.py seu_video.mp4")
        sys.exit(1)

    try:
        scanner = VideoObjectScanner(sys.argv[1], max_width=800)
        scanner.run()
    except Exception as e:
        print(f"Erro ao executar o scanner: {e}")
