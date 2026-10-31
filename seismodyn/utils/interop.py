import pandas as pd
import numpy as np
from ..systems.generators import BuildingGenerator
from .._brand import NAME as _BRAND_NAME

class SAP2000Interop:
    @staticmethod
    def import_from_csv(file_path: str):
        """
        Imports building properties from a SAP2000/ETABS exported CSV.
        Expected format: Story, Mass, Stiffness
        """
        try:
            df = pd.read_csv(file_path)
            # Ensure columns exist
            required = ['Story', 'Mass', 'Stiffness']
            if not all(col in df.columns for col in required):
                raise ValueError(f"CSV must contain columns: {required}")
            
            n_stories = len(df)
            masses = df['Mass'].values
            stiffnesses = df['Stiffness'].values
            
            print(f"{_BRAND_NAME}: Importando edificio de {n_stories} pisos desde SAP2000 CSV.")
            return BuildingGenerator.create_shear_building(n_stories, masses, stiffnesses)
        except Exception as e:
            print(f"Error al importar desde SAP2000: {e}")
            return None

    @staticmethod
    def export_results_to_csv(results, file_path: str):
        """
        Exports time history results to CSV for external processing.
        """
        data = {"Time": results.t}
        for i in range(results.u.shape[1]):
            data[f"Disp_Story_{i+1}"] = results.u[:, i]
            data[f"Vel_Story_{i+1}"] = results.v[:, i]
            data[f"Accel_Story_{i+1}"] = results.a[:, i]
            
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
        print(f"{_BRAND_NAME}: Resultados exportados exitosamente a {file_path}")
