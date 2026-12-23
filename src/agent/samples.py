import csv
from functools import lru_cache

from .tools import ROOT, Device


@lru_cache(maxsize=1)
def samples():
    result = {}
    with (ROOT / "fixtures/ai4i2020.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            device = Device(
                type=row["Type"],
                air_temperature_k=float(row["Air temperature [K]"]),
                process_temperature_k=float(row["Process temperature [K]"]),
                rotational_speed_rpm=int(row["Rotational speed [rpm]"]),
                torque_nm=float(row["Torque [Nm]"]),
                tool_wear_min=int(row["Tool wear [min]"]),
            )
            result[int(row["UDI"])] = device.model_dump()
    return result
