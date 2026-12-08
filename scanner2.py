import sys
import cv2
import numpy as np

class CompleteVideoScanner:
    def __init__(self, video_path: str, max_width: int = 900):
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

        # Parâmetros de fluxo óptico (para as linhas de rastro)
        self.feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.color = np.random.randint(0, 255, (100, 3))
        
        ret, self.old_frame = self.cap.read()
        if not ret:
            raise ValueError("Vídeo vazio ou corrompido.")
            
        self.old_frame = cv2.resize(self.old_frame, (self.width, self.height))
        self.old_gray = cv2.cvtColor(self.old_frame, cv2.COLOR_BGR2GRAY)
        self.p0 = cv2.goodFeaturesToTrack(self.old_gray, mask=None, **self.feature_params)
        self.mask = np.zeros_like(self.old_frame)

    def _estimate_depth_and_scale(self, w: int, h: int, y: int) -> tuple[str, float]:
        """Estima a profundidade relativa e o tamanho aparente."""
        relative_size = (w * h) / (self.width * self.height)
        
        if relative_size > 0.25 or y > (self.height * 0.65):
            depth_label = "Muito Próximo"
        elif relative_size > 0.08 or y > (self.height * 0.35):
            depth_label = "Distancia Media"
        else:
            depth_label = "Longe / Fundo"
            
        return depth_label, round(relative_size * 100, 1)

    def _process_optical_flow(self, frame: np.ndarray, frame_gray: np.ndarray) -> np.ndarray:
        """Desenha as linhas de rastro do movimento (Optical Flow)."""
        img = frame.copy()
        
        if self.p0 is not None and len(self.p0) > 0:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray, self.p0, None, **self.lk_params)
            if p1 is not None:
                good_new = p1[st == 1]
                good_old = self.p0[st == 1]

                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = map(int, new.ravel())
                    c, d = map(int, old.ravel())
                    # Desenha a linha de rastro colorida
                    self.mask = cv2.line(self.mask, (a, b), (c, d), self.color[i].tolist(), 2)
                    img = cv2.circle(img, (a, b), 4, self.color[i].tolist(), -1)

                img = cv2.add(img, self.mask)
                self.p0 = good_new.reshape(-1, 1, 2)
            else:
                self.p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
        else:
            self.p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
            
        return img

    def _process_holistic_objects(self, img: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """Detecta o corpo inteiro do objeto, desenha as caixas e calcula a profundidade."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        processed_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)

        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 31, 5)

        kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_large)
        dilated = cv2.dilate(closed, kernel_large, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = self.width * self.height

        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if (frame_area * 0.01) < area < (frame_area * 0.60):
                x, y, w, h = cv2.boundingRect(cnt)
                
                aspect_ratio = w / float(h)
                if 0.15 < aspect_ratio < 6.5:
                    depth, scale_pct = self._estimate_depth_and_scale(w, h, y)
                    
                    # Desenha a silhueta em verde
                    cv2.drawContours(img, [cnt], -1, (0, 255, 0), 2)
                    
                    # Desenha a Caixa Delimitadora (Bounding Box) em laranja
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 165, 255), 2)
                    
                    # Texto descritivo com tamanho e profundidade
                    label = f"Escala: {scale_pct}% | {depth}"
                    cv2.putText(img, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        return img

    def run(self):
        print("Executando Scanner Completo (Rastros + Caixas + Profundidade)... Pressione 'q' para sair.")

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (self.width, self.height))
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Aplica o rastreamento por linhas (Optical Flow)
            img = self._process_optical_flow(frame, frame_gray)

            # 2. Aplica as caixas delimitadoras e profundidade sobre o mesmo frame
            img = self._process_holistic_objects(img, frame)

            self.old_gray = frame_gray.copy()
            cv2.imshow('Scanner Completo - Rastreamento e Silhueta', img)

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso correto: python scanner.py seu_video.mp4")
        sys.exit(1)

    try:
        scanner = CompleteVideoScanner(sys.argv[1])
        scanner.run()
    except Exception as e:
        print(f"Erro: {e}")
