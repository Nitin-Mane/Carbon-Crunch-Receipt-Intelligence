from statistics import median

from app.domain.models import OCRToken


class ReadingOrderService:
    """Reconstruct line order from token geometry without changing OCR text."""

    def order(self, tokens: list[OCRToken]) -> list[OCRToken]:
        if not tokens:
            return []
        median_height = max(1.0, float(median(token.height for token in tokens)))
        tolerance = median_height * 0.60
        lines: list[list[OCRToken]] = []
        for token in sorted(tokens, key=lambda item: (item.top, item.left)):
            center = token.top + token.height / 2
            best_line = None
            best_distance = float("inf")
            for line in lines:
                line_center = sum(item.top + item.height / 2 for item in line) / len(line)
                distance = abs(center - line_center)
                if distance <= tolerance and distance < best_distance:
                    best_line, best_distance = line, distance
            if best_line is None:
                lines.append([token])
            else:
                best_line.append(token)

        lines.sort(key=lambda line: min(token.top for token in line))
        ordered = []
        for line_index, line in enumerate(lines):
            for token in sorted(line, key=lambda item: item.left):
                ordered.append(token.model_copy(update={"line": line_index}))
        return ordered
