import xlsxwriter
import pandas as pd
import imageio.v2 as iio
import numpy as np
import xarray as xr
import json
import math
from pathlib import Path


import tempfile
import os
    
class ReportWriter:
    
    def __init__(self, path):
            
        self.sheets = {}
        self.track_occupied_rows_in_sheets = {}
    
        self.exel_writer = pd.ExcelWriter(path, engine='xlsxwriter', engine_kwargs={"options": {"nan_inf_to_errors": True}})
        self.workbook = self.exel_writer.book
        
        self.jsonl_path = Path(path).with_suffix(".jsonl")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self.sheet_headers = {}
        
        self.temp_files = []
        
        # formating
        self.wrap_format = self.workbook.add_format({'text_wrap': True})
        # Add a header format.
        self.header_format = self.workbook.add_format({
            'bold': True,
            'text_wrap': True,
            'valign': 'top',
            'fg_color': '#D7E4BC',
            'border': 1})


    def append_row_to_sheet(self, sheet_name, values, start_col=0, header=False):
        values = list(values)
        if sheet_name in self.exel_writer.sheets and not sheet_name in self.sheets:
            print("WARNING, this will overwrite values")
        worksheet = self._get_sheet(sheet_name)
        start_row = self.track_occupied_rows_in_sheets.get(sheet_name, 0)

        for i, val in enumerate(values):
            if type(val) == str and (val.lower().endswith(".png") or val.lower().endswith(".jpg")):
                self._insert_img(sheet_name, img_path, start_row, start_col+i)
                # try:
                # except:
                #     print("Do you have version 3.2.2 of xlsxwirter installed?!")
                continue
            if type(val) == np.ndarray:
                self._insert_img_from_np(sheet_name, val, start_row, start_col+i)
                continue
            worksheet.write(start_row, start_col+i, val, self.header_format if header else {})

        self.track_occupied_rows_in_sheets[sheet_name] = start_row+1

        worksheet.autofit()
        self.sheets[sheet_name] = worksheet
        self._append_jsonl_row(sheet_name, values, start_row, start_col, header)

    def append_xarray_as_sheet(self, sheet_name, xarray: xr.DataArray):
        full_name = sheet_name
        if len(sheet_name) > 31: sheet_name = sheet_name[:31]
        worksheet = self._get_sheet(sheet_name)
        start_row = self.track_occupied_rows_in_sheets.get(sheet_name, 0)
        
        for d in range(1,len(xarray.coords.dims)):
            assert xarray.coords[xarray.coords.dims[d]].dtype != pd.MultiIndex, "multi index dimensions must be at oth index, will fail otherwise"
        
        
        col_offset = 1 # one for descriptions
        # get length of multi index to calc offset
        if xarray.coords[xarray.coords.dims[0]].dtype == pd.MultiIndex:
            col_offset = len(xarray.indexes[xarray.coords.dims[0]][0])
        
        # Get the dimensions of the dataframe.
        # (max_row, max_col) = xarray.to_pandas().shape
        # print("Shape of dataframe", max_row, max_col)
        pd_arr = xarray.to_pandas()
        max_row = pd_arr.shape[0] + 1
        
        # write table
        pd_arr.to_excel(self.exel_writer, sheet_name=sheet_name, startrow=start_row+1, header=False)

        # write header
        # if len(pd_arr.shape) == 1:
        #     # Write columns
        #     pass # seem like we don't have headers if there's only one column right
        #     # for col_num, value in enumerate(pd_arr.values):
        #     #     worksheet.write(start_row, col_num + col_offset, value, self.header_format)
        # else:
        if hasattr(pd_arr, "columns"):
            # Write columns
            for col_num, value in enumerate(pd_arr.columns.values):
                worksheet.write(start_row, col_num + col_offset, value, self.header_format)
            
        self.track_occupied_rows_in_sheets[sheet_name] = start_row+max_row
        
    def save_and_close(self):
        self.exel_writer.close()
        if not self.jsonl_file.closed:
            self.jsonl_file.close()
        
        # Clean up temporary files
        for path in self.temp_files:
            os.unlink(path)
        
    def _get_sheet(self, sheet_name):
        worksheet = None
        if sheet_name in self.sheets:
            worksheet = self.sheets[sheet_name]
        else:
            worksheet = self.workbook.add_worksheet(sheet_name)
            self.sheets[sheet_name] = worksheet
        return worksheet

    def _to_json_value(self, value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return {"type": "ndarray", "shape": list(value.shape)}
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, (list, tuple)):
            return [self._to_json_value(v) for v in value]
        if isinstance(value, dict):
            return {str(k): self._to_json_value(v) for k, v in value.items()}
        return value

    def _append_jsonl_row(self, sheet_name, values, row, start_col, header):
        json_values = [self._to_json_value(value) for value in values]
        if header and len(json_values) > 1:
            self.sheet_headers[sheet_name] = [str(value) for value in json_values]

        entry = {
            "sheet": sheet_name,
            "row": row,
            "start_col": start_col,
            "header": header,
            "values": json_values,
        }

        headers = self.sheet_headers.get(sheet_name)
        if not header and headers is not None and len(headers) == len(json_values):
            entry["mapping"] = dict(zip(headers, json_values))

        self.jsonl_file.write(json.dumps(entry, sort_keys=True) + "\n")
        self.jsonl_file.flush()
        
    def _insert_img(self, sheet_name, img_path, row_idx, col_idx, scale=0.5):
        worksheet = self._get_sheet(sheet_name)
        
        img = iio.imread(img_path)
               
        worksheet.set_column(col_idx, col_idx+1, self._px_to_col_units(img.shape[1]*scale))
        worksheet.set_row(row_idx, self._px_to_row_units(img.shape[0]*scale))
        worksheet.insert_image(row_idx, col_idx, img_path, {'x_scale': scale, 'y_scale': scale})
        
    def _px_to_col_units(self, px):     return (1/7.17)     *px
    def _px_to_row_units(self, px):     return (1/1.3)      *px
    # def row_to_col_units(self, row_units):
    # def col_to_row_units(self, col_units):

    def _insert_img_from_np(self, sheet_name, np_array, row_idx, col_idx, scale=0.5):
        assert np_array.shape[-1] == 3
        assert len(np_array.shape) == 3
        assert np_array.min() >= 0.0 and np_array.max() <= 1.0
        
        worksheet = self._get_sheet(sheet_name)
        
        worksheet.set_column(col_idx, col_idx+1, self._px_to_col_units(np_array.shape[1])*scale)
        worksheet.set_row(row_idx, self._px_to_row_units(np_array.shape[0])*scale)
        
          # Save image to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            self.temp_files.append(tmp.name)  # Keep track of temp files
            iio.imwrite(
                tmp.name,
                (np_array * 255).astype(np.uint8),
            )
    
            # Insert image into worksheet
            worksheet.insert_image(row_idx, col_idx, tmp.name, {'x_scale': scale, 'y_scale': scale})

            
if __name__ == "__main__":
    
    
    rp = ReportWriter("./test.xlsx")
    
    rp.append_row_to_sheet("Test1", ["test val", "val1", "val1", "val1", "val1"], header=True)
    rp.append_row_to_sheet("Test1", ["test val", 1,2,3,4,738.545])
    
    import numpy as np
    import xarray as xr
    arr = xr.DataArray(
        np.random.randn(2, 3), coords=[("x", [10, 20]), ("y", ["a", "b", "c"])]
    )
    rp.append_xarray_as_sheet("Test2", arr)
    rp.append_xarray_as_sheet("Test2", arr)
    arr_stack = xr.DataArray(
        np.random.randn(2, 3, 4), coords=[("x", ["10", "20"]), ("y", ["a", "b", "c"]), ("z", ["1","2","3","4"])]
    )
    arr_stack = arr_stack.stack(all_views=("x","y"))
    # NOTE: will throw a weird error if multiindex coord is not at indeex 0! --> transpose()
    rp.append_xarray_as_sheet("Test2", arr_stack.transpose() )
    
    rand_img = np.random.rand(128, 256, 3)
    
    img_path = "./assets/test_img.png"
    if Path(img_path).exists():
        rp.append_row_to_sheet("Test imgs", ["", "img 1", "img 1", "img 1", "img 1"])
        rp.append_row_to_sheet("Test imgs", ["from_path", img_path, img_path, img_path, img_path])
        rp.append_row_to_sheet("Test imgs", ["from_numpy_array", rand_img, rand_img, rand_img, rand_img])
    
    rp.save_and_close()
