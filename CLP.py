import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import traceback

# =========================
# Data structures
# =========================

@dataclass
class Container:
    container_id: str
    X: float
    Y: float
    Z: float
    max_weight: float

    @property
    def volume(self) -> float:
        return self.X * self.Y * self.Z

@dataclass
class Box:
    box_uid: str   # unique instance id (box_id#i)
    box_id: str    # original id
    x: float
    y: float
    z: float
    weight: float
    volume: float

@dataclass
class Placement:
    box_uid: str
    box_id: str
    x: float
    y: float
    z: float
    lx: float
    ly: float
    lz: float
    weight: float
    layer_index: int
    shelf_index: int
    order_in_shelf: int

# =========================
# IO helpers
# =========================

def load_input_excel(path: str) -> Tuple[Container, List[Box]]:
    cont_df = pd.read_excel(path, sheet_name="Container")
    boxes_df = pd.read_excel(path, sheet_name="Boxes")

    if cont_df.shape[0] != 1:
        raise ValueError("Container sheet must have exactly one row.")

    c_row = cont_df.iloc[0]
    container = Container(
        container_id=str(c_row["container_id"]),
        X=float(c_row["length_x"]),
        Y=float(c_row["width_y"]),
        Z=float(c_row["height_z"]),
        max_weight=float(c_row["max_weight"])
    )

    # Ensure required columns exist
    required_cols = ["box_id", "length_x", "width_y", "height_z", "weight"]
    for col in required_cols:
        if col not in boxes_df.columns:
            raise ValueError(f"Boxes sheet missing column: {col}")

    if "qty" not in boxes_df.columns:
        boxes_df["qty"] = 1

    # Expand quantity into individual instances
    expanded_rows = []
    for _, r in boxes_df.iterrows():
        qty = int(r["qty"])
        for i in range(1, qty + 1):
            box_uid = f"{r['box_id']}#{i}"
            x, y, z = float(r["length_x"]), float(r["width_y"]), float(r["height_z"])
            w = float(r["weight"])
            expanded_rows.append(Box(
                box_uid=box_uid,
                box_id=str(r["box_id"]),
                x=x, y=y, z=z,
                weight=w,
                volume=x*y*z
            ))

    return container, expanded_rows

# =========================
# Packing heuristic:
# Layered (Z) + shelf (Y) + fill along X
# =========================

class Shelf:
    def __init__(self, y_start: float, depth_y: float, container_x: float):
        self.y_start = y_start        # shelf origin on Y
        self.depth_y = depth_y        # fixed allowed Y size for items on this shelf
        self.cursor_x = 0.0           # how far we've filled along X
        self.items: List[Placement] = []
        self.container_x = container_x

    def can_place(self, box: Box) -> bool:
        return (box.y <= self.depth_y) and (self.cursor_x + box.x <= self.container_x)

    def place(self, box: Box, z_start: float, layer_index: int, shelf_index: int) -> Placement:
        p = Placement(
            box_uid=box.box_uid,
            box_id=box.box_id,
            x=self.cursor_x,
            y=self.y_start,
            z=z_start,
            lx=box.x, ly=box.y, lz=box.z,
            weight=box.weight,
            layer_index=layer_index,
            shelf_index=shelf_index,
            order_in_shelf=len(self.items) + 1
        )
        self.items.append(p)
        self.cursor_x += box.x
        return p

def pack_boxes(container: Container, boxes: List[Box]) -> Tuple[List[Placement], List[Dict], Dict]:
    too_big = []
    fit_candidates: List[Box] = []
    for b in boxes:
        if b.x > container.X or b.y > container.Y or b.z > container.Z:
            too_big.append({"box_uid": b.box_uid, "box_id": b.box_id, "reason": "too_big_for_container"})
        else:
            fit_candidates.append(b)

    fit_candidates.sort(key=lambda b: (b.z, b.y, b.x, b.volume), reverse=True)

    placements: List[Placement] = []
    unplaced: List[Dict] = list(too_big)

    used_weight = 0.0
    used_volume = 0.0
    z_cursor = 0.0
    layer_index = 0
    remaining_boxes = fit_candidates.copy()

    def can_add_by_caps(b: Box) -> bool:
        if used_weight + b.weight > container.max_weight:
            return False
        if used_volume + b.volume > container.volume:
            return False
        return True

    while remaining_boxes and z_cursor < container.Z:
        tallest_idx = None
        tallest_z = -1.0
        for i, b in enumerate(remaining_boxes):
            if b.z <= (container.Z - z_cursor):
                tallest_idx = i
                tallest_z = b.z
                break
        if tallest_idx is None:
            break

        layer_h = tallest_z
        layer_index += 1
        z_start = z_cursor

        shelves: List[Shelf] = []
        y_cursor = 0.0
        shelf_index = 0

        i = 0
        while i < len(remaining_boxes):
            b = remaining_boxes[i]
            if b.z > layer_h:
                i += 1
                continue

            if not can_add_by_caps(b):
                reason = "weight_cap" if used_weight + b.weight > container.max_weight else "volume_cap"
                unplaced.append({"box_uid": b.box_uid, "box_id": b.box_id, "reason": reason})
                remaining_boxes.pop(i)
                continue

            placed_here: Optional[Placement] = None
            for s_idx, s in enumerate(shelves):
                if s.can_place(b):
                    placed_here = s.place(b, z_start=z_start, layer_index=layer_index, shelf_index=s_idx+1)
                    break

            if placed_here is None:
                if y_cursor + b.y <= container.Y:
                    shelf_index += 1
                    new_shelf = Shelf(y_start=y_cursor, depth_y=b.y, container_x=container.X)
                    placed_here = new_shelf.place(b, z_start=z_start, layer_index=layer_index, shelf_index=shelf_index)
                    shelves.append(new_shelf)
                    y_cursor += new_shelf.depth_y
                else:
                    i += 1
                    continue

            if placed_here:
                placements.append(placed_here)
                used_weight += b.weight
                used_volume += b.volume
                remaining_boxes.pop(i)
            else:
                i += 1

        z_cursor += layer_h

    for b in remaining_boxes:
        reason = "no_space_or_height_left"
        if used_weight >= container.max_weight:
            reason = "weight_cap"
        elif used_volume >= container.volume:
            reason = "volume_cap"
        unplaced.append({"box_uid": b.box_uid, "box_id": b.box_id, "reason": reason})

    summary = {
        "container_id": container.container_id,
        "container_X": container.X,
        "container_Y": container.Y,
        "container_Z": container.Z,
        "container_max_weight": container.max_weight,
        "container_volume": container.volume,
        "total_boxes": len(boxes),
        "placed_boxes": len(placements),
        "unplaced_boxes": len(unplaced),
        "used_weight": used_weight,
        "weight_utilization_pct": (used_weight / container.max_weight * 100.0) if container.max_weight > 0 else 0.0,
        "used_volume": used_volume,
        "volume_utilization_pct": (used_volume / container.volume * 100.0) if container.volume > 0 else 0.0,
        "layers_built": layer_index
    }

    return placements, unplaced, summary

# =========================
# Output writer - single sheet, back-to-front then left-to-right
# =========================
def write_output_excel(
    out_path: str,
    placements: List[Placement],
    unplaced: List[Dict],
    summary: Dict
) -> None:
    # Build DF
    if placements:
        dfp = pd.DataFrame([p.__dict__ for p in placements])[[
            "box_uid","box_id","x","y","z","lx","ly","lz",
            "weight","layer_index","shelf_index","order_in_shelf"
        ]]
        # Sort: back-to-front (y asc), left-to-right (x asc), bottom-to-top (z asc)
        dfp = dfp.sort_values(["y", "x", "z", "box_id"]).reset_index(drop=True)
    else:
        dfp = pd.DataFrame(columns=[
            "box_uid","box_id","x","y","z","lx","ly","lz",
            "weight","layer_index","shelf_index","order_in_shelf"
        ])

    # Ensure we don't hit Excel's 31-char sheet-name limit
    sheet_name = "Placements_B2F_L2R"  # <= 31 chars

    # Safely overwrite the output file
    out_path = Path(out_path)
    if out_path.exists():
        out_path.unlink()

    with pd.ExcelWriter(out_path, engine="openpyxl", mode="w") as writer:
        dfp.to_excel(writer, sheet_name=sheet_name, index=False)

# =========================
# Main runner
# =========================
def run_clp(input_excel: str = "clp_input_template.xlsx", output_excel: str = "clp_output1.xlsx") -> None:
    container, boxes = load_input_excel(input_excel)
    placements, unplaced, summary = pack_boxes(container, boxes)
    write_output_excel(output_excel, placements, unplaced, summary)

# =========================
# Script entry
# =========================
if __name__ == "__main__":
    here = Path(__file__).parent
    input_path  = here / "clp_input_template.xlsx"
    output_path = here / "clp_output1.xlsx"

    print(f"[CLP] Output Excel  : {output_path}")

    try:
        run_clp(str(input_path), str(output_path))
        print("✅ Done: output written.")
    except Exception:
        print("❌ Error while running CLP:")
        traceback.print_exc()
