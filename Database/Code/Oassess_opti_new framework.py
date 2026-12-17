from nsga2_core import evolve
import os
import numpy as np
import pandas as pd
import random
from scipy.interpolate import make_interp_spline, interp1d, UnivariateSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import time


Path = os.path.dirname(os.path.abspath(__file__))
targetwatershed = "Liaohe"

nws = 30






ENGINEERING_BMP_UPGRADE_PROBABILITY = 0.5



MANAGEMENT_BMP_INITIAL_PROB = {
    'Period1': 0.5,
    'Period2': 0.2,
    'Period3': 0.2,
    'Period4': 0.5
}



DAILY_BMP_PROB = {
    'Period1': 0.5,
    'Period2': 0.2,
    'Period3': 0.2,
    'Period4': 0.5
}


MONTHLY_OPTIMIZATION_PARAMS = {
    'pop_size': 100,
    'n_gen': 500,
    'crossover_rate': 0.9,
    'mutation_rate': 0.2
}


DAILY_OPTIMIZATION_PARAMS = {
    'pop_size': 50,
    'n_gen': 100,
    'crossover_rate': 0.9,
    'mutation_rate': 0.1
}



df = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP", engine='openpyxl')
BMP_TYPES = df.columns[1:].tolist()


df_bmp_efficiencies = df.iloc[:-1, :]


BMP_EFFICIENCIES = {bmp: df_bmp_efficiencies.iloc[:, idx + 1].values for idx, bmp in enumerate(BMP_TYPES)}

BMP_COSTS = {bmp: df.iloc[-1, idx + 1] for idx, bmp in enumerate(BMP_TYPES)}


VFS_BMPs = [bmp for bmp in BMP_TYPES if bmp.startswith('VFS')]
WL_BMPs = [bmp for bmp in BMP_TYPES if bmp.startswith('WL')]
PN_BMPs = [bmp for bmp in BMP_TYPES if bmp.startswith('PN')]
GW_BMPs = [bmp for bmp in BMP_TYPES if bmp.startswith('GW')]
NM_BMPs = [bmp for bmp in BMP_TYPES if bmp.startswith('NM')]

BMP_CLASSES = [VFS_BMPs, WL_BMPs, PN_BMPs, GW_BMPs, NM_BMPs]


HYDROLOGICAL_PERIODS = {
    'Period1': (0, 58),
    'Period2': (59, 150),
    'Period3': (151, 211),
    'Period4': (212, 364)
}

def excel2np(path, name):
    df = pd.read_excel(path, sheet_name=name, engine='openpyxl')
    npArray = df.to_numpy()
    mask = np.isin(npArray, pd.unique(df.select_dtypes('object').values.ravel()), invert=True)
    npArray[~mask] = 0
    return npArray.astype(float)


class MonthlyOBJ():
    """
    Monthly-scale optimization objective function class
    Directly perform monthly-scale optimization based on annual-scale BMPs position and scale information
    Optimize the selection of biomass level for engineering BMPs, deployment probability 100%
    Example: Annual-scale VFS_G5 -> Monthly-scale can choose VFS_G5 (no change), VFS_G5S or VFS_G5F (change)
    """
    def __init__(self):
        """
        Initialize the monthly-scale optimization objective function class
        """




        H_data = excel2np(os.path.join(Path, "Liaohe.xlsx"), "H")[:, 1:]
        if np.allclose(H_data[0, :], 0):
            H = H_data[1:, :]
        else:
            H = H_data
        
        R_data = excel2np(os.path.join(Path, "Liaohe.xlsx"), "R")[:, 1:]
        if np.allclose(R_data[0, :], 0):
            self.rawR = R_data[1:, :]
        else:
            self.rawR = R_data
        self.H = H
        self.nws = nws
        self.eps = 29
        
        self.annual_bmp_config = self._load_annual_config()
        
       
        self.daily_E = self._load_daily_E()
        
        self.period_E = self._calculate_period_E()
        

        self.BMP_TYPES = BMP_TYPES
        self.BMP_EFFICIENCIES = BMP_EFFICIENCIES
        self.BMP_COSTS = BMP_COSTS
        self.BMP_CLASSES = BMP_CLASSES

        df_mgmt_eff = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-M", engine='openpyxl')
        self.MANAGEMENT_BMP_TYPES = df_mgmt_eff.columns[1:].tolist()
        mgmt_eff_data = df_mgmt_eff.to_numpy()
        mgmt_mask = np.isin(mgmt_eff_data, pd.unique(df_mgmt_eff.select_dtypes('object').values.ravel()), invert=True)
        mgmt_eff_data[~mgmt_mask] = 0
        if np.allclose(mgmt_eff_data[0, 1:], 0):
            mgmt_eff_data = mgmt_eff_data[1:, 1:]
        else:
            mgmt_eff_data = mgmt_eff_data[:, 1:]
        self.MANAGEMENT_EFFICIENCIES = {bmp: mgmt_eff_data[:, idx] for idx, bmp in enumerate(self.MANAGEMENT_BMP_TYPES)}

        df_mgmt_cost = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-MC", engine='openpyxl')
        self.MANAGEMENT_COSTS = {}
        mgmt_cost_data = df_mgmt_cost.to_numpy()
        mgmt_cost_mask = np.isin(mgmt_cost_data, pd.unique(df_mgmt_cost.select_dtypes('object').values.ravel()), invert=True)
        mgmt_cost_data[~mgmt_cost_mask] = 0
        if np.allclose(mgmt_cost_data[0, 1:], 0):
            mgmt_cost_data = mgmt_cost_data[1:, 1:]
        else:
            mgmt_cost_data = mgmt_cost_data[:, 1:]
        for idx, bmp in enumerate(self.MANAGEMENT_BMP_TYPES):
            self.MANAGEMENT_COSTS[bmp] = mgmt_cost_data[:, idx]

        self.MANAGEMENT_START_DAYS = {}
        df_mgmt_days = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-MD", engine='openpyxl')
        for _, row in df_mgmt_days.iterrows():
            bmp_name = row.iloc[0]
            if pd.isna(bmp_name):
                continue
            days = [int(d) for d in row.iloc[1:].tolist() if pd.notna(d) and d != 0]
            self.MANAGEMENT_START_DAYS[bmp_name] = days
  
        self.management_prob = MANAGEMENT_BMP_INITIAL_PROB.copy()
        
        df_capacity = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-Y", engine='openpyxl')
        self.BMP_CAPACITY_THRESHOLDS = {row.iloc[0]: row.iloc[1] for _, row in df_capacity.iterrows()}
        
        self.period_constraints = {}
        
        
        self._build_bmp_mapping()
        
        self.watershed_bmp_index_map = {}
        for watershed_idx in range(nws):
            if watershed_idx in self.annual_bmp_config:
                bmp_list = []
                for annual_bmp in self.annual_bmp_config[watershed_idx]:
                    if annual_bmp in self.annual_to_monthly_bmps:
                        monthly_options = self.annual_to_monthly_bmps[annual_bmp]
                        if len(monthly_options) > 0:
                            bmp_list.append(annual_bmp)
                self.watershed_bmp_index_map[watershed_idx] = bmp_list
            else:
                self.watershed_bmp_index_map[watershed_idx] = []
        
        self.max_bmps_per_watershed = max(len(bmp_list) for bmp_list in self.watershed_bmp_index_map.values()) if self.watershed_bmp_index_map else 0

        self.allow_engineering_upgrade = True
    
    def _load_annual_config(self):
        
        config_path = os.path.join(Path, "Liaohe.xlsx")
        
        data = excel2np(config_path, "BMP-year")[:, 1:]  
        
        if np.allclose(data[0, :], 0):
            data = data[1:, :] 
        
        df = pd.read_excel(config_path, sheet_name="BMP-year", engine='openpyxl')
        bmp_types = df.columns[1:].tolist()  
        
        config = {}
        for watershed_idx in range(data.shape[0]):  
            bmps = []
            for bmp_idx, bmp_type in enumerate(bmp_types):
                if data[watershed_idx, bmp_idx] == 1:
                    bmps.append(bmp_type)
            config[watershed_idx] = bmps
        
        return config
    
    def _load_daily_E(self):
        
        data = excel2np(os.path.join(Path, "Liaohe.xlsx"), "E")[:, 1:]  
        
        if np.allclose(data[0, :], 0):
            data = data[1:, :]  
        
        daily_E = data.T
         
        return daily_E
    
    def _calculate_period_E(self):

        period_E = {}
        
        for period_name, day_ranges in HYDROLOGICAL_PERIODS.items():

            if isinstance(day_ranges, tuple) and len(day_ranges) == 2 and isinstance(day_ranges[0], int):

                start_idx, end_idx = day_ranges
                day_indices = list(range(start_idx, end_idx + 1))
            else:

                day_indices = []
                for day_range in day_ranges:
                    start_idx, end_idx = day_range
                    day_indices.extend(range(start_idx, end_idx + 1))
            

            if len(self.daily_E.shape) == 3:
                period_daily_E = self.daily_E[day_indices, :, :]
                period_E_sum = np.sum(period_daily_E, axis=0)

                period_E[period_name] = period_E_sum.T
            else:
                period_daily_E = self.daily_E[day_indices, :]
                period_E_sum = np.sum(period_daily_E, axis=0)

                period_E[period_name] = period_E_sum.reshape(-1, 1).T
        
        return period_E
    
    def _get_bmp_priority(self, bmp_name, base_name):
        """
        Get BMP priority for sorting
        Upgrade order: base version < A < S < B < F
        
        Args:
            bmp_name: BMP name (e.g., VFS_G5S)
            base_name: Base BMP name (e.g., VFS_G5)
        
        Returns:
            priority: Priority level (lower number = higher priority)
        """
        if bmp_name == base_name:
            return 0
        
        suffix = bmp_name[len(base_name):]
        if not suffix:
            return 0
        

        priority_map = {
            'A': 1,
            'S': 2,
            'B': 3,
            'F': 4
        }
        

        first_char = suffix[0] if suffix else ''
        if first_char == '_' and len(suffix) > 1:
            first_char = suffix[1]
        
        if first_char in priority_map:
            return priority_map[first_char]
        

        return 100 + ord(first_char) if first_char else 200
    
    def _build_bmp_mapping(self):
        
        self.annual_to_monthly_bmps = {}
        
        for annual_bmp in set(sum(self.annual_bmp_config.values(), [])):
           
            monthly_options = [annual_bmp]
            

            for monthly_bmp in BMP_TYPES:
                if monthly_bmp.startswith(annual_bmp) and monthly_bmp != annual_bmp:
                    remaining = monthly_bmp[len(annual_bmp):]
                    if remaining and (remaining[0] == '_' or remaining[0].isalpha()):
                        if monthly_bmp not in monthly_options:
                            monthly_options.append(monthly_bmp)
                    elif not remaining:
                        pass
            
            monthly_options.sort(key=lambda x: self._get_bmp_priority(x, annual_bmp))
            self.annual_to_monthly_bmps[annual_bmp] = monthly_options
    
    def calculate_reduction(self, watershed_idx, bmp_type, temp_E):
        reduction_efficiency = self.BMP_EFFICIENCIES[bmp_type][watershed_idx]
        
        capacity_threshold = self.BMP_CAPACITY_THRESHOLDS.get(bmp_type, float('inf'))
        
        z = self.HnVE(self.H, self.rawR[:, 0], temp_E, self.nws, watershed_idx)
        inflow_load = np.sum(z[:, 0])
        
        potential_reduction = inflow_load * reduction_efficiency
        
        if potential_reduction >= capacity_threshold:
            adjusted_efficiency = capacity_threshold / inflow_load
            return adjusted_efficiency
        else:
            return reduction_efficiency
    
    def HnVE(self, H, R, E, n, k):
        y = np.dot(H, (np.eye(n, dtype=int) - np.diag(R)))
        for i in range(n):
            y[k, i] = 0
        y[k, k] = 1
        v = np.zeros([n, 1])
        v[k] = 1
        z = y
        for i in range(n - 1):
            z = np.dot(z, y)
        z = np.dot(z, v)
        z = np.dot(np.diag(z.reshape(1, -1)[0]), E.T)
        return z
    
    def translation(self, x, period_name):
        """
        Convert decision variables to actual BMP configuration and pollutant reduction effect
        
        Args:
            x: Decision variable matrix
                For each annual-scale BMP in each watershed, select the corresponding monthly-scale BMP option
                Example: If annual-scale has VFS_G5, decision variable selects 0 or 1, corresponding to VFS_G5S or VFS_G5F
            period_name: Hydrological period name
        
        Returns:
            temp_E: Pollutant load after reduction
            total_cost: Total cost (only counts monthly-scale optimization cost)
            bmp_implementation: BMP implementation status
        """

        period_range = HYDROLOGICAL_PERIODS[period_name]
        if isinstance(period_range, tuple):
            day_indices = list(range(period_range[0], period_range[1] + 1))
        else:
            day_indices = []
            for dr in period_range:
                day_indices.extend(range(dr[0], dr[1] + 1))
        temp_daily_E = self.daily_E[day_indices, :].copy()
        total_cost = 0
        bmp_implementation = {i: [] for i in range(nws)}
        
        for watershed_idx in range(nws):
            if watershed_idx in self.watershed_bmp_index_map:
                annual_bmps = self.watershed_bmp_index_map[watershed_idx]
                for bmp_idx, annual_bmp in enumerate(annual_bmps):
                    if annual_bmp in self.annual_to_monthly_bmps:
                        monthly_options = self.annual_to_monthly_bmps[annual_bmp]
                        if len(monthly_options) > 0:
                            if self.allow_engineering_upgrade:
                                choice_idx = int(x[watershed_idx, bmp_idx]) % len(monthly_options)
                            else:
                                choice_idx = 0
                            selected_monthly_bmp = monthly_options[choice_idx]
                            
                            current_period_E = np.sum(temp_daily_E, axis=0).reshape(1, -1)
                            reduction_efficiency = self.calculate_reduction(
                                watershed_idx, selected_monthly_bmp, current_period_E
                            )
                            
                            temp_daily_E[:, watershed_idx] *= (1 - reduction_efficiency)
                            
                            monthly_cost = self.BMP_COSTS[selected_monthly_bmp]
                            total_cost += monthly_cost
                            
                            bmp_implementation[watershed_idx].append(selected_monthly_bmp)

            selected_management = set()
            prob = self.management_prob.get(period_name, 0.2)
            for mgmt_bmp in self.MANAGEMENT_BMP_TYPES:
                start_days = self.MANAGEMENT_START_DAYS.get(mgmt_bmp, [])
                for start_day in start_days:
                    if start_day not in day_indices:
                        continue
                    if random.random() < prob:
                        if mgmt_bmp in ("FE20", "FE40") and (("FE20" in selected_management) or ("FE40" in selected_management)):
                            continue
                        eff = self.MANAGEMENT_EFFICIENCIES[mgmt_bmp][watershed_idx]
                        apply_idx = [i for i, d in enumerate(day_indices) if d >= start_day]
                        if apply_idx:
                            temp_daily_E[apply_idx, watershed_idx] *= (1 - eff)
                        cost = self.MANAGEMENT_COSTS[mgmt_bmp][watershed_idx]
                        total_cost += cost
                        bmp_implementation[watershed_idx].append(f"{mgmt_bmp}(start={start_day})")
                        selected_management.add(mgmt_bmp)
        
        temp_E = np.sum(temp_daily_E, axis=0).reshape(1, -1)
        return temp_E, total_cost, bmp_implementation
    
    def translation_by_month(self, x, period_name, fixed_monthly_bmps=None):
        month_indices = get_month_day_indices(period_name)
        months = get_period_months(period_name)
        period_range = HYDROLOGICAL_PERIODS[period_name]
        if isinstance(period_range, tuple):
            day_indices = list(range(period_range[0], period_range[1] + 1))
        else:
            day_indices = []
            for dr in period_range:
                day_indices.extend(range(dr[0], dr[1] + 1))
        
        temp_daily_E = self.daily_E[day_indices, :].copy()
        total_cost = 0
        bmp_implementation_by_month = {month: {i: [] for i in range(nws)} for month in months}
        monthly_costs = {month: 0 for month in months}
        

        implemented_management_bmps = {i: {} for i in range(nws)}
        
        first_unfixed_month_idx = None
        for month_idx, month in enumerate(months):
            if fixed_monthly_bmps is None or month not in fixed_monthly_bmps:
                first_unfixed_month_idx = month_idx
                break
        
        for month_idx, month in enumerate(months):
            month_day_indices = month_indices[month]
            month_positions = [day_indices.index(d) for d in month_day_indices if d in day_indices]
            
            for watershed_idx in range(nws):
                if watershed_idx in self.watershed_bmp_index_map:
                    annual_bmps = self.watershed_bmp_index_map[watershed_idx]
                    for bmp_idx, annual_bmp in enumerate(annual_bmps):
                        if annual_bmp in self.annual_to_monthly_bmps:
                            monthly_options = self.annual_to_monthly_bmps[annual_bmp]
                            if len(monthly_options) > 0:
                                if fixed_monthly_bmps is not None and month in fixed_monthly_bmps:
                                    if watershed_idx in fixed_monthly_bmps[month]:
                                        fixed_bmps = fixed_monthly_bmps[month][watershed_idx]
                                        selected_monthly_bmp = None
                                        for fixed_bmp in fixed_bmps:
                                            if fixed_bmp in monthly_options:
                                                selected_monthly_bmp = fixed_bmp
                                                break
                                        if selected_monthly_bmp is None:
                                            selected_monthly_bmp = monthly_options[0]
                                    else:
                                        if self.allow_engineering_upgrade:
                                            if first_unfixed_month_idx is not None:
                                                choice_idx = int(x[first_unfixed_month_idx, watershed_idx, bmp_idx]) % len(monthly_options)
                                            else:
                                                choice_idx = int(x[month_idx, watershed_idx, bmp_idx]) % len(monthly_options)
                                        else:
                                            choice_idx = 0
                                        selected_monthly_bmp = monthly_options[choice_idx]
                                else:
                                    if self.allow_engineering_upgrade:
                                        if first_unfixed_month_idx is not None:
                                            choice_idx = int(x[first_unfixed_month_idx, watershed_idx, bmp_idx]) % len(monthly_options)
                                        else:
                                            choice_idx = int(x[month_idx, watershed_idx, bmp_idx]) % len(monthly_options)
                                    else:
                                        choice_idx = 0
                                    selected_monthly_bmp = monthly_options[choice_idx]
                                
                                month_E = temp_daily_E[month_positions, :].sum(axis=0).reshape(1, -1)
                                reduction_efficiency = self.calculate_reduction(
                                    watershed_idx, selected_monthly_bmp, month_E
                                )
                                
                                temp_daily_E[month_positions, watershed_idx] *= (1 - reduction_efficiency)
                                
                                monthly_cost = self.BMP_COSTS[selected_monthly_bmp]
                                monthly_costs[month] += monthly_cost
                                total_cost += monthly_cost
                                
                                bmp_implementation_by_month[month][watershed_idx].append(selected_monthly_bmp)
            
            prob = self.management_prob.get(period_name, 0.2)
            for watershed_idx in range(nws):
                selected_management = set()
                added_bmp_strings = set()
                for mgmt_bmp in self.MANAGEMENT_BMP_TYPES:
                    start_days = self.MANAGEMENT_START_DAYS.get(mgmt_bmp, [])
                    for start_day in start_days:
                        if start_day not in day_indices:
                            continue
                        if start_day not in month_day_indices:
                            continue
                        if mgmt_bmp in implemented_management_bmps[watershed_idx]:
                            continue
                        
                        bmp_string = f"{mgmt_bmp}(start={start_day})"
                        if bmp_string in added_bmp_strings:
                            continue  
                        
                        if random.random() < prob:
                            if mgmt_bmp in ("FE20", "FE40") and (("FE20" in selected_management) or ("FE40" in selected_management)):
                                continue
                            implemented_management_bmps[watershed_idx][mgmt_bmp] = start_day
                            eff = self.MANAGEMENT_EFFICIENCIES[mgmt_bmp][watershed_idx]
                            apply_idx = [i for i, d in enumerate(day_indices) if d >= start_day]
                            if apply_idx:
                                temp_daily_E[apply_idx, watershed_idx] *= (1 - eff)
                            cost = self.MANAGEMENT_COSTS[mgmt_bmp][watershed_idx]
                            monthly_costs[month] += cost
                            total_cost += cost
                            bmp_implementation_by_month[month][watershed_idx].append(bmp_string)
                            added_bmp_strings.add(bmp_string) 
                            selected_management.add(mgmt_bmp)
            
            for watershed_idx in range(nws):
                for mgmt_bmp, start_day in implemented_management_bmps[watershed_idx].items():
                    if mgmt_bmp in bmp_implementation_by_month[month][watershed_idx]:
                        continue
                    eff = self.MANAGEMENT_EFFICIENCIES[mgmt_bmp][watershed_idx]
                    apply_idx = [i for i, d in enumerate(day_indices) if d >= start_day]
                    if apply_idx:
                        temp_daily_E[apply_idx, watershed_idx] *= (1 - eff)
        
        temp_E = np.sum(temp_daily_E, axis=0).reshape(1, -1)
        return temp_E, total_cost, bmp_implementation_by_month, monthly_costs
    
    def obj(self, pop, period_name):
    
        H = self.H
        nws = self.nws
        eps = self.eps
        contributions = np.zeros([np.size(pop, 0), nws])
        bmp_implementation = [{} for _ in range(np.size(pop, 0))]
        total_costs = np.zeros(np.size(pop, 0))
        
        for i in range(np.size(pop, 0)):
            E, total_cost, bmp_implementation[i] = self.translation(pop[i], period_name)
            z = self.HnVE(H, self.rawR[:, 0], E, nws, eps)
            contributions[i, :] = z[:nws, 0]
            total_costs[i] = total_cost
        
        total_contributions = np.sum(contributions, axis=1)
        return total_contributions, total_costs, contributions, bmp_implementation
    
    def obj_by_month(self, pop, period_name, fixed_monthly_bmps=None):
        H = self.H
        nws = self.nws
        eps = self.eps
        contributions = np.zeros([np.size(pop, 0), nws])
        bmp_implementation_by_month_list = []
        total_costs = np.zeros(np.size(pop, 0))
        monthly_costs_list = []
        
        for i in range(np.size(pop, 0)):
            E, total_cost, bmp_impl_by_month, monthly_costs = self.translation_by_month(
                pop[i], period_name, fixed_monthly_bmps
            )
            z = self.HnVE(H, self.rawR[:, 0], E, nws, eps)
            contributions[i, :] = z[:nws, 0]
            total_costs[i] = total_cost
            bmp_implementation_by_month_list.append(bmp_impl_by_month)
            monthly_costs_list.append(monthly_costs)
        
        total_contributions = np.sum(contributions, axis=1)
        return total_contributions, total_costs, contributions, bmp_implementation_by_month_list, monthly_costs_list


class NSGA2_Monthly:
    def __init__(self, obj, pop_size=100, n_gen=500, crossover_rate=0.9, mutation_rate=0.1):
        self.obj = obj
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.pareto_fronts = []
        self.all_solutions = []
        self.all_bmp_implementations = []
    
    def initialize_population(self):
        max_bmps_per_watershed = self.obj.max_bmps_per_watershed
        pop = np.zeros((self.pop_size, nws, max_bmps_per_watershed), dtype=int)
        
        for i in range(self.pop_size):
            for watershed_idx in range(nws):
                if watershed_idx in self.obj.watershed_bmp_index_map:
                    annual_bmps = self.obj.watershed_bmp_index_map[watershed_idx]
                    for bmp_idx, annual_bmp in enumerate(annual_bmps):
                        if annual_bmp in self.obj.annual_to_monthly_bmps:
                            monthly_options = self.obj.annual_to_monthly_bmps[annual_bmp]
                            if len(monthly_options) > 0:
                                pop[i, watershed_idx, bmp_idx] = np.random.randint(len(monthly_options))
        
        return pop
    
    def initialize_population_by_month(self, period_name, fixed_monthly_bmps=None):
        month_indices = get_month_day_indices(period_name)
        months = sorted(month_indices.keys())
        num_months = len(months)
        max_bmps_per_watershed = self.obj.max_bmps_per_watershed
        pop = np.zeros((self.pop_size, num_months, nws, max_bmps_per_watershed), dtype=int)
        
        first_unfixed_month_idx = None
        for month_idx, month in enumerate(months):
            if fixed_monthly_bmps is None or month not in fixed_monthly_bmps:
                first_unfixed_month_idx = month_idx
                break
        
        for i in range(self.pop_size):
            for month_idx, month in enumerate(months):
                if fixed_monthly_bmps is not None and month in fixed_monthly_bmps:
                    continue
                
                for watershed_idx in range(nws):
                    if watershed_idx in self.obj.watershed_bmp_index_map:
                        annual_bmps = self.obj.watershed_bmp_index_map[watershed_idx]
                        for bmp_idx, annual_bmp in enumerate(annual_bmps):
                            if annual_bmp in self.obj.annual_to_monthly_bmps:
                                monthly_options = self.obj.annual_to_monthly_bmps[annual_bmp]
                                if len(monthly_options) > 0:
                                    if first_unfixed_month_idx is not None:
                                        if month_idx == first_unfixed_month_idx:
                                            pop[i, month_idx, watershed_idx, bmp_idx] = np.random.randint(len(monthly_options))
                                        else:
                                            pop[i, month_idx, watershed_idx, bmp_idx] = pop[i, first_unfixed_month_idx, watershed_idx, bmp_idx]
                                    else:
                                        pop[i, month_idx, watershed_idx, bmp_idx] = np.random.randint(len(monthly_options))
        
        return pop
    
    def evaluate_population(self, pop, period_name):
        total_contributions, total_costs, contributions, bmp_implementation = self.obj.obj(pop, period_name)
        return total_contributions, total_costs, bmp_implementation, contributions
    
    def non_dominated_sort(self, pop, total_costs, total_contributions, constraint_threshold):
        n = len(pop)
        fronts = []
        domination_count = np.zeros(n)
        dominated_solutions = [[] for _ in range(n)]
        rank = np.zeros(n)
        
        feasible = total_contributions < constraint_threshold
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    if feasible[i] and not feasible[j]:
                        dominated_solutions[i].append(j)
                    elif feasible[j] and not feasible[i]:
                        domination_count[i] += 1
                    elif feasible[i] == feasible[j]:
                        if (total_costs[i] <= total_costs[j] and total_contributions[i] <= total_contributions[j]) and \
                           (total_costs[i] < total_costs[j] or total_contributions[i] < total_contributions[j]):
                            dominated_solutions[i].append(j)
                        elif (total_costs[j] <= total_costs[i] and total_contributions[j] <= total_contributions[i]) and \
                             (total_costs[j] < total_costs[i] or total_contributions[j] < total_contributions[i]):
                            domination_count[i] += 1
        
        front = 0
        current_front = [i for i in range(n) if domination_count[i] == 0]
        
        while current_front:
            fronts.append(current_front)
            next_front = []
            for u in current_front:
                rank[u] = front
                for v in dominated_solutions[u]:
                    domination_count[v] -= 1
                    if domination_count[v] == 0:
                        next_front.append(v)
            front += 1
            current_front = next_front
        
        return fronts, rank
    
    def crossover(self, parent1, parent2):
        if np.random.rand() < self.crossover_rate:
            point = np.random.randint(1, parent1.size)
            child1 = np.concatenate((parent1.flatten()[:point], parent2.flatten()[point:])).reshape(parent1.shape)
            child2 = np.concatenate((parent2.flatten()[:point], parent1.flatten()[point:])).reshape(parent2.shape)
            return child1, child2
        return parent1, parent2
    
    def mutate(self, individual):
        if np.random.rand() < self.mutation_rate:
            if len(individual.shape) == 2:
                watershed_idx = np.random.randint(individual.shape[0])
                bmp_idx = np.random.randint(individual.shape[1])
                individual[watershed_idx, bmp_idx] = np.random.randint(10)
            elif len(individual.shape) == 3:
                month_idx = np.random.randint(individual.shape[0])
                watershed_idx = np.random.randint(individual.shape[1])
                bmp_idx = np.random.randint(individual.shape[2])
                individual[month_idx, watershed_idx, bmp_idx] = np.random.randint(10)
        return individual
    
    def optimize(self, period_name, constraint_threshold):
        pop = self.initialize_population()
        
        pareto_solutions = []
        pareto_costs = []
        pareto_contributions = []
        pareto_bmp_implementations = []
        
        all_costs = []
        all_contributions = []
        
        for gen, pop, fronts, scores in evolve(
                self, pop, lambda p: self.evaluate_population(p, period_name), constraint_threshold):
            total_contributions, total_costs, bmp_implementation, _ = scores
            all_costs.extend(total_costs.tolist())
            all_contributions.extend(total_contributions.tolist())
            
            if fronts:
                first_front = fronts[0]
                for idx in first_front:
                    if (total_costs[idx], total_contributions[idx]) in zip(pareto_costs, pareto_contributions):
                        continue
                    is_dominated = False
                    for i in range(len(pareto_solutions)):
                        if (pareto_costs[i] <= total_costs[idx] and 
                            pareto_contributions[i] <= total_contributions[idx] and
                            (pareto_costs[i] < total_costs[idx] or pareto_contributions[i] < total_contributions[idx])):
                            is_dominated = True
                            break
                    if not is_dominated:
                        to_remove = []
                        for i in range(len(pareto_solutions)):
                            if (total_costs[idx] <= pareto_costs[i] and 
                                total_contributions[idx] <= pareto_contributions[i] and
                                (total_costs[idx] < pareto_costs[i] or total_contributions[idx] < pareto_contributions[i])):
                                to_remove.append(i)
                        for i in reversed(to_remove):
                            pareto_solutions.pop(i)
                            pareto_costs.pop(i)
                            pareto_contributions.pop(i)
                            pareto_bmp_implementations.pop(i)
                        pareto_solutions.append(pop[idx])
                        pareto_costs.append(total_costs[idx])
                        pareto_contributions.append(total_contributions[idx])
                        pareto_bmp_implementations.append(bmp_implementation[idx])
            
            if fronts:
                first_front = fronts[0]
                feasible_count = sum(1 for i in first_front if total_contributions[i] < constraint_threshold)
                print(f"Generation {gen+1} ({period_name}): Pareto front contains {len(first_front)} solutions")
                print(f"  Cost range: [{min([total_costs[i] for i in first_front]):.2f}, {max([total_costs[i] for i in first_front]):.2f}]")
                print(f"  Contribution range: [{min([total_contributions[i] for i in first_front]):.2f}, {max([total_contributions[i] for i in first_front]):.2f}]")
                print(f"  Feasible solutions: {feasible_count}/{len(first_front)}")
        
        if pareto_solutions:
            feasible_pareto = [i for i in range(len(pareto_solutions)) if pareto_contributions[i] < constraint_threshold]
            print(f"\nFinal Pareto front contains {len(pareto_solutions)} solutions:")
            print(f"  Feasible solutions (contribution < {constraint_threshold:.2f}): {len(feasible_pareto)}/{len(pareto_solutions)}")
            for i in range(len(pareto_solutions)):
                feasible_mark = "✓" if pareto_contributions[i] < constraint_threshold else "✗"
                print(f"  Solution {i+1} [{feasible_mark}]: Cost = {pareto_costs[i]:.2f}, Contribution = {pareto_contributions[i]:.2f}")
        
        if pareto_solutions:
            pareto_costs_array = np.array(pareto_costs)
            pareto_contrib_array = np.array(pareto_contributions)
            baseline = np.sum(self.obj.period_E[period_name])
            reduction = baseline - pareto_contrib_array
            efficiency = reduction / (pareto_costs_array + 1e-9)
            
            feasible_mask = pareto_contrib_array < constraint_threshold
            if np.any(feasible_mask):
                feasible_efficiency = efficiency.copy()
                feasible_efficiency[~feasible_mask] = -np.inf
                best_idx = int(np.argmax(feasible_efficiency))
            else:
                best_idx = int(np.argmax(efficiency))
            
            baseline = np.sum(self.obj.period_E[period_name])
            return (pareto_solutions[best_idx], pareto_costs[best_idx], 
                   pareto_contributions[best_idx], pareto_bmp_implementations[best_idx],
                   pareto_solutions, pareto_costs, pareto_contributions,
                   all_costs, all_contributions, baseline)
        else:
            baseline = np.sum(self.obj.period_E[period_name])
            return None, None, None, None, [], [], [], [], [], baseline
    
    def sync_unfixed_months_eng_bmps(self, pop, period_name, fixed_monthly_bmps=None):
        month_indices = get_month_day_indices(period_name)
        months = sorted(month_indices.keys())
        
        first_unfixed_month_idx = None
        for month_idx, month in enumerate(months):
            if fixed_monthly_bmps is None or month not in fixed_monthly_bmps:
                first_unfixed_month_idx = month_idx
                break
        
        if first_unfixed_month_idx is None:
            return  
        
        for i in range(pop.shape[0]):
            for month_idx, month in enumerate(months):
                if fixed_monthly_bmps is not None and month in fixed_monthly_bmps:
                    continue  
                if month_idx == first_unfixed_month_idx:
                    continue  
                
                pop[i, month_idx, :, :] = pop[i, first_unfixed_month_idx, :, :]
    
    def optimize_by_month(self, period_name, constraint_threshold, fixed_monthly_bmps=None):
        pop = self.initialize_population_by_month(period_name, fixed_monthly_bmps)
        
        pareto_solutions = []
        pareto_costs = []
        pareto_contributions = []
        pareto_bmp_implementations = []
        pareto_monthly_costs = []
        
        all_costs = []
        all_contributions = []
        
        for gen, pop, fronts, scores in evolve(
                self, pop, lambda p: self.obj.obj_by_month(p, period_name, fixed_monthly_bmps),
                constraint_threshold, repair=lambda p: self.sync_unfixed_months_eng_bmps(
                    p, period_name, fixed_monthly_bmps)):
            total_contributions, total_costs, _, current_bmp_impl_list, current_monthly_costs_list = scores
            current_pareto_front = fronts[0]
            current_total_costs, current_total_contributions = total_costs, total_contributions
            current_pop = pop
            all_costs.extend(total_costs.tolist())
            all_contributions.extend(total_contributions.tolist())
            
            if current_pareto_front:
                for idx in current_pareto_front:
                    if 0 <= idx < len(current_pop) and idx < len(current_total_costs) and idx < len(current_total_contributions):
                        if (current_total_costs[idx], current_total_contributions[idx]) in zip(pareto_costs, pareto_contributions):
                            continue
                        is_dominated = False
                        for i in range(len(pareto_solutions)):
                            if (pareto_costs[i] <= current_total_costs[idx] and 
                                pareto_contributions[i] <= current_total_contributions[idx] and
                                (pareto_costs[i] < current_total_costs[idx] or pareto_contributions[i] < current_total_contributions[idx])):
                                is_dominated = True
                                break
                        if not is_dominated:
                            to_remove = []
                            for i in range(len(pareto_solutions)):
                                if (current_total_costs[idx] <= pareto_costs[i] and 
                                    current_total_contributions[idx] <= pareto_contributions[i] and
                                    (current_total_costs[idx] < pareto_costs[i] or current_total_contributions[idx] < pareto_contributions[i])):
                                    to_remove.append(i)
                            for i in reversed(to_remove):
                                pareto_solutions.pop(i)
                                pareto_costs.pop(i)
                                pareto_contributions.pop(i)
                                pareto_bmp_implementations.pop(i)
                                pareto_monthly_costs.pop(i)
                            pareto_solutions.append(current_pop[idx])
                            pareto_costs.append(current_total_costs[idx])
                            pareto_contributions.append(current_total_contributions[idx])
                            pareto_bmp_implementations.append(current_bmp_impl_list[idx])
                            pareto_monthly_costs.append(current_monthly_costs_list[idx])
        
        if pareto_solutions:
            feasible_indices = [i for i in range(len(pareto_solutions)) if pareto_contributions[i] < constraint_threshold]
            if feasible_indices:
                best_idx = min(feasible_indices, key=lambda i: (pareto_costs[i], pareto_contributions[i]))
            else:
                pareto_costs_array = np.array(pareto_costs)
                pareto_contrib_array = np.array(pareto_contributions)
                baseline = np.sum(self.obj.period_E[period_name])
                reduction = baseline - pareto_contrib_array
                efficiency = reduction / (pareto_costs_array + 1e-9)
                best_idx = np.argmax(efficiency)
            
            best_solution = pareto_solutions[best_idx]
            best_cost = pareto_costs[best_idx]
            best_contribution = pareto_contributions[best_idx]
            best_bmp_impl_by_month = pareto_bmp_implementations[best_idx]
            best_monthly_costs = pareto_monthly_costs[best_idx]
            baseline = np.sum(self.obj.period_E[period_name])
        else:
            best_solution = None
            best_cost = None
            best_contribution = None
            best_bmp_impl_by_month = None
            best_monthly_costs = None
            baseline = np.sum(self.obj.period_E[period_name])
        
        return best_solution, best_cost, best_contribution, best_bmp_impl_by_month, \
               pareto_solutions, pareto_costs, pareto_contributions, \
               all_costs, all_contributions, baseline, best_monthly_costs


def get_period_day_indices(period_name):

    period_range = HYDROLOGICAL_PERIODS[period_name]
    if isinstance(period_range, tuple) and len(period_range) == 2 and isinstance(period_range[0], int):
        start_idx, end_idx = period_range
        return list(range(start_idx, end_idx + 1))
    else:
        day_indices = []
        for day_range in period_range:
            start_idx, end_idx = day_range
            day_indices.extend(range(start_idx, end_idx + 1))
        return day_indices


def get_period_months(period_name):
    
    if period_name == 'Period1':
        return [1, 2]
    elif period_name == 'Period2':
        return [3, 4, 5]
    elif period_name == 'Period3':
        return [6, 7]
    elif period_name == 'Period4':
        return [8, 9, 10, 11, 12]
    else:
        return []


def get_month_day_indices(period_name):
    
    
    month_ranges = {
        1: (0, 30),      
        2: (31, 58),    
        3: (59, 89),    
        4: (90, 119),   
        5: (120, 150),   
        6: (151, 180),   
        7: (181, 211),   
        8: (212, 242),   
        9: (243, 272),   
        10: (273, 303),  
        11: (304, 333),  
        12: (334, 364)  
    }
    
    months = get_period_months(period_name)
    if not months:
        return {}
    
    month_indices = {}
    for month in months:
        start_idx, end_idx = month_ranges[month]
        month_indices[month] = list(range(start_idx, end_idx + 1))
    
    return month_indices


def get_month_from_day(day_index):

    if 0 <= day_index <= 30:
        return 1
    elif 31 <= day_index <= 58:
        return 2
    elif 59 <= day_index <= 89:
        return 3
    elif 90 <= day_index <= 119:
        return 4
    elif 120 <= day_index <= 150:
        return 5
    elif 151 <= day_index <= 180:
        return 6
    elif 181 <= day_index <= 211:
        return 7
    elif 212 <= day_index <= 242:
        return 8
    elif 243 <= day_index <= 272:
        return 9
    elif 273 <= day_index <= 303:
        return 10
    elif 304 <= day_index <= 333:
        return 11
    elif 334 <= day_index <= 364:
        return 12
    else:
        return None


def evaluate_month_exceedance_probability(daily_results, period_name, month, daily_constraints):
  
    month_indices = get_month_day_indices(period_name)
    if month not in month_indices:
        return 0.0, 0, 0
    
    month_day_indices = month_indices[month]
    total_days = 0
    exceedance_days = 0
    
    for day in month_day_indices:
        constraint_value = daily_constraints[day]
        if constraint_value == 0:
            continue
        
        total_days += 1
        if day in daily_results and daily_results[day] is not None:
            contribution = daily_results[day]['contribution']
            if contribution >= constraint_value:
                exceedance_days += 1
    
    if total_days == 0:
        return 0.0, 0, 0
    
    exceedance_probability = exceedance_days / total_days
    return exceedance_probability, total_days, exceedance_days


def upgrade_engineering_bmp(bmp_name, monthly_options):
    if bmp_name not in monthly_options:
        return None
    
    current_idx = monthly_options.index(bmp_name)
    if current_idx < len(monthly_options) - 1:
        return monthly_options[current_idx + 1]
    else:
        return None


def calculate_incremental_cost(old_bmp, new_bmp, bmp_costs):
   
    old_cost = bmp_costs.get(old_bmp, 0)
    new_cost = bmp_costs.get(new_bmp, 0)
    return new_cost - old_cost


def calculate_contribution_from_bmps(monthly_bmp_impl, period_name, monthly_obj, fixed_monthly_bmps=None):

    month_indices = get_month_day_indices(period_name)
    months = get_period_months(period_name)
    
    period_range = HYDROLOGICAL_PERIODS[period_name]
    if isinstance(period_range, tuple):
        day_indices = list(range(period_range[0], period_range[1] + 1))
    else:
        day_indices = []
        for dr in period_range:
            day_indices.extend(range(dr[0], dr[1] + 1))
    
    temp_daily_E = monthly_obj.daily_E[day_indices, :].copy()
    
    implemented_management_bmps = {i: {} for i in range(monthly_obj.nws)}
    
    for month in months:
        month_day_indices = month_indices[month]
        month_positions = [day_indices.index(d) for d in month_day_indices if d in day_indices]
        month_bmps = monthly_bmp_impl.get(month, {})
        
        for watershed_idx in range(monthly_obj.nws):
            bmps = month_bmps.get(watershed_idx, [])
            if not isinstance(bmps, list):
                bmps = []
            
            for bmp in bmps:
                if not isinstance(bmp, str):
                    continue
                
                if '(' not in bmp or 'start=' not in bmp:
                    month_E = temp_daily_E[month_positions, :].sum(axis=0).reshape(1, -1)
                    reduction_efficiency = monthly_obj.calculate_reduction(
                        watershed_idx, bmp, month_E
                    )
                    temp_daily_E[month_positions, watershed_idx] *= (1 - reduction_efficiency)
                
                else:
                    try:
                        mgmt_bmp_name = bmp.split('(')[0]
                        start_day_str = bmp.split('start=')[1].split(')')[0]
                        start_day = int(start_day_str)
                        
                        if mgmt_bmp_name in implemented_management_bmps[watershed_idx]:
                            continue
                        
                        implemented_management_bmps[watershed_idx][mgmt_bmp_name] = start_day
                        
                        eff = monthly_obj.MANAGEMENT_EFFICIENCIES[mgmt_bmp_name][watershed_idx]
                        if period_name == 'Dry':
                            if start_day in day_indices:
                                start_pos = next(i for i, d in enumerate(day_indices) if d == start_day)
                                apply_idx = list(range(start_pos, len(day_indices)))
                            else:
                                apply_idx = []
                        else:
                            apply_idx = [i for i, d in enumerate(day_indices) if d >= start_day]
                        
                        if apply_idx:
                            temp_daily_E[apply_idx, watershed_idx] *= (1 - eff)
                    except (ValueError, IndexError):
                        continue
        
        for watershed_idx in range(monthly_obj.nws):
            for mgmt_bmp_name, start_day in implemented_management_bmps[watershed_idx].items():
                month_bmps = monthly_bmp_impl.get(month, {})
                month_bmps_list = month_bmps.get(watershed_idx, [])
                if any(bmp.startswith(mgmt_bmp_name + '(') for bmp in month_bmps_list if isinstance(bmp, str)):
                    continue
                
                eff = monthly_obj.MANAGEMENT_EFFICIENCIES[mgmt_bmp_name][watershed_idx]
                apply_idx = [i for i, d in enumerate(day_indices) if d >= start_day]
                
                if apply_idx:
                    temp_daily_E[apply_idx, watershed_idx] *= (1 - eff)
    

    temp_E = np.sum(temp_daily_E, axis=0).reshape(1, -1)
    
    H = monthly_obj.H
    nws = monthly_obj.nws
    eps = monthly_obj.eps
    z = monthly_obj.HnVE(H, monthly_obj.rawR[:, 0], temp_E, nws, eps)
    total_contribution = np.sum(z[:, 0])
    
    return total_contribution


def calculate_monthly_costs_from_bmps(monthly_bmp_impl, months, monthly_obj):
    
    monthly_costs = {month: 0 for month in months}
    nws = monthly_obj.nws
    
    eng_bmp_deployment_month = {i: {} for i in range(nws)}
    
    mgmt_bmp_deployment_month = {i: {} for i in range(nws)}
    
    for month in months:
        month_bmps = monthly_bmp_impl.get(month, {})
        
        for ws_idx in range(nws):
            bmps = month_bmps.get(ws_idx, [])
            if not isinstance(bmps, list):
                bmps = []
            
            for bmp in bmps:
                if not isinstance(bmp, str):
                    continue
                
                if '(' not in bmp or 'start=' not in bmp:
                    if bmp in monthly_obj.BMP_COSTS:
                        if bmp not in eng_bmp_deployment_month[ws_idx]:
                            eng_bmp_deployment_month[ws_idx][bmp] = month
                            monthly_costs[month] += monthly_obj.BMP_COSTS[bmp]
                                
                else:
                    mgmt_bmp_name = bmp.split('(')[0]
                    if mgmt_bmp_name in monthly_obj.MANAGEMENT_COSTS:
                        
                        if mgmt_bmp_name not in mgmt_bmp_deployment_month[ws_idx]:
                            
                            mgmt_bmp_deployment_month[ws_idx][mgmt_bmp_name] = month
                            monthly_costs[month] += monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][ws_idx]
                       
    
    return monthly_costs


def calculate_initial_monthly_costs_by_type(initial_bmp_impl, period_name, monthly_obj):
   
    months = get_period_months(period_name)
    nws = monthly_obj.nws
    
    monthly_eng_costs = {month: 0 for month in months}
    monthly_mgmt_costs = {month: 0 for month in months}
    

    first_month = months[0]
    for ws_idx in range(nws):
        bmps = initial_bmp_impl.get(ws_idx, [])
        if not isinstance(bmps, list):
            bmps = []
        
        for bmp in bmps:
            if not isinstance(bmp, str):
                continue
            
            if '(' not in bmp or 'start=' not in bmp:
                if bmp in monthly_obj.BMP_COSTS:
                    monthly_eng_costs[first_month] += monthly_obj.BMP_COSTS[bmp]
            
            else:
                mgmt_bmp_name = bmp.split('(')[0]
                if mgmt_bmp_name in monthly_obj.MANAGEMENT_COSTS:
                    try:
                        start_day_str = bmp.split('start=')[1].split(')')[0]
                        start_day = int(start_day_str)
                        
                        month_indices = get_month_day_indices(period_name)
                        for month in months:
                            if start_day in month_indices.get(month, []):
                                monthly_mgmt_costs[month] += monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][ws_idx]
                                break
                    except:
                        monthly_mgmt_costs[first_month] += monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][ws_idx]
    
    return monthly_eng_costs, monthly_mgmt_costs


def calculate_final_monthly_costs_from_configs(monthly_bmp_configs, monthly_obj):
   
    monthly_eng_costs = {}
    monthly_mgmt_costs = {}
    nws = monthly_obj.nws
    
    for month, month_bmps in monthly_bmp_configs.items():
        month_eng_cost = 0
        month_mgmt_cost = 0
        
        if not isinstance(month_bmps, dict):
            monthly_eng_costs[month] = 0
            monthly_mgmt_costs[month] = 0
            continue
        
        for ws_idx in range(nws):
            bmps = month_bmps.get(ws_idx, [])
            if not isinstance(bmps, list):
                bmps = []
            

            seen_bmps = set() 
            
            for bmp in bmps:
                if not isinstance(bmp, str):
                    continue
                
                if '(' not in bmp or 'start=' not in bmp:
                    if bmp not in seen_bmps:
                        if bmp in monthly_obj.BMP_COSTS:
                            month_eng_cost += monthly_obj.BMP_COSTS[bmp]
                        seen_bmps.add(bmp)

                else:
                    mgmt_bmp_name = bmp.split('(')[0]
                    if mgmt_bmp_name not in seen_bmps:
                        if mgmt_bmp_name in monthly_obj.MANAGEMENT_COSTS:
                            month_mgmt_cost += monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][ws_idx]
                        seen_bmps.add(mgmt_bmp_name)
        
        monthly_eng_costs[month] = month_eng_cost
        monthly_mgmt_costs[month] = month_mgmt_cost
    
    return monthly_eng_costs, monthly_mgmt_costs


def adjust_monthly_bmps_for_feedback(monthly_obj, period_name, current_monthly_bmps, adjustment_count, next_month):
    
    adjusted_management_prob = monthly_obj.management_prob[period_name]
    
    month_indices = get_month_day_indices(period_name)
    if next_month in month_indices:
        next_month_day_indices = month_indices[next_month]
        
        has_management_bmp_in_next_month = False
        for mgmt_bmp in monthly_obj.MANAGEMENT_BMP_TYPES:
            start_days = monthly_obj.MANAGEMENT_START_DAYS.get(mgmt_bmp, [])
            for start_day in start_days:
                if start_day in next_month_day_indices:
                    has_management_bmp_in_next_month = True
                    break
            if has_management_bmp_in_next_month:
                break
        
        if has_management_bmp_in_next_month:
            adjusted_management_prob = min(1.0, adjusted_management_prob + 0.1)
    
    return adjusted_management_prob


class DailyOBJ():
    
    def __init__(self, monthly_obj, monthly_bmp_implementation, period_name):
       
        self.monthly_obj = monthly_obj
        self.monthly_bmp_implementation = monthly_bmp_implementation
        self.period_name = period_name
        
        self.H = monthly_obj.H
        self.rawR = monthly_obj.rawR
        self.nws = monthly_obj.nws
        self.eps = monthly_obj.eps
        self.daily_E = monthly_obj.daily_E  
        
        df_daily_eff = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-D", engine='openpyxl')
        self.DAILY_BMP_TYPES = df_daily_eff.columns[1:].tolist()
        daily_eff_data = df_daily_eff.to_numpy()
        daily_mask = np.isin(daily_eff_data, pd.unique(df_daily_eff.select_dtypes('object').values.ravel()), invert=True)
        daily_eff_data[~daily_mask] = 0
        if np.allclose(daily_eff_data[0, 1:], 0):
            daily_eff_data = daily_eff_data[1:, 1:]  
        else:
            daily_eff_data = daily_eff_data[:, 1:]   
        self.DAILY_EFFICIENCIES = {bmp: daily_eff_data[:, idx] for idx, bmp in enumerate(self.DAILY_BMP_TYPES)}
        
        df_daily_cost = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP-DC", engine='openpyxl')
        self.DAILY_COSTS = {}
        daily_cost_data = df_daily_cost.to_numpy()
        daily_cost_mask = np.isin(daily_cost_data, pd.unique(df_daily_cost.select_dtypes('object').values.ravel()), invert=True)
        daily_cost_data[~daily_cost_mask] = 0
        if np.allclose(daily_cost_data[0, 1:], 0):
            daily_cost_data = daily_cost_data[1:, 1:]
        else:
            daily_cost_data = daily_cost_data[:, 1:]
        for idx, bmp in enumerate(self.DAILY_BMP_TYPES):
            self.DAILY_COSTS[bmp] = daily_cost_data[:, idx]
        
        df_constraints = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="CN", engine='openpyxl')
        constraints_dict = {}
        for idx, row in df_constraints.iterrows():
            if idx == 0:
                try:
                    day_num = int(row.iloc[0])
                    if day_num < 1 or day_num > 365:
                        continue  
                except (ValueError, TypeError):
                    continue  
            
            try:
                day_num = int(row.iloc[0])  
                constraint_val = float(row.iloc[1])  
                if 1 <= day_num <= 365:
                    constraints_dict[day_num] = constraint_val
            except (ValueError, TypeError, IndexError):
                continue
        
        self.daily_constraints = np.zeros(365)
        for day_num in range(1, 366):
            if day_num in constraints_dict:
                self.daily_constraints[day_num - 1] = constraints_dict[day_num]  
            else:
                self.daily_constraints[day_num - 1] = 0.0  
        
        self.daily_bmp_prob = DAILY_BMP_PROB.copy()
        
        self.DR_BMPs = ['DR-50', 'DR-70', 'DR-100']
        self.DR_BMPs = [bmp for bmp in self.DR_BMPs if bmp in self.DAILY_BMP_TYPES]
        
    
    def HnVE(self, H, R, E, n, k):
       
        y = np.dot(H, (np.eye(n, dtype=int) - np.diag(R)))
        for i in range(n):
            y[k, i] = 0
        y[k, k] = 1
        v = np.zeros([n, 1])
        v[k] = 1
        z = y
        for i in range(n - 1):
            z = np.dot(z, y)
        z = np.dot(z, v)
        z = np.dot(np.diag(z.reshape(1, -1)[0]), E.T)
        return z
    
    def translation(self, x, day):
        

        daily_E = self.daily_E[day, :].copy()
        
        daily_cost = 0
        daily_bmp_impl = {i: [] for i in range(self.nws)}
        
        prob = self.daily_bmp_prob.get(self.period_name, 0.5)
        for watershed_idx in range(self.nws):
            selected_dr_bmp = None
            dr_bmp_indices = []
            for bmp_idx, daily_bmp in enumerate(self.DAILY_BMP_TYPES):
                if daily_bmp in self.DR_BMPs:
                    dr_bmp_indices.append((bmp_idx, daily_bmp))
                    if x[watershed_idx, bmp_idx] == 1:
                        if selected_dr_bmp is None:
                            selected_dr_bmp = (bmp_idx, daily_bmp)
                        else:
                            x[watershed_idx, bmp_idx] = 0
            
            for bmp_idx, daily_bmp in enumerate(self.DAILY_BMP_TYPES):
                if x[watershed_idx, bmp_idx] == 1:
                    if daily_bmp in self.DR_BMPs:
                        if selected_dr_bmp is not None and (bmp_idx, daily_bmp) != selected_dr_bmp:
                            continue  
                    
                    if random.random() < prob:
                        eff = self.DAILY_EFFICIENCIES[daily_bmp][watershed_idx]
                        daily_E[watershed_idx] *= (1 - eff)
                        cost = self.DAILY_COSTS[daily_bmp][watershed_idx]
                        daily_cost += cost
                        daily_bmp_impl[watershed_idx].append(daily_bmp)
        
        day_indices = get_period_day_indices(self.period_name)
        if day in day_indices:
            day_pos = day_indices.index(day)
            
            for watershed_idx in range(self.nws):
                if watershed_idx in self.monthly_bmp_implementation:
                    bmp_list = self.monthly_bmp_implementation[watershed_idx]
                    if not isinstance(bmp_list, list):
                        print(f"Warning: monthly_bmp_implementation[{watershed_idx}] is not a list, type: {type(bmp_list)}, value: {bmp_list}")
                        continue
                    for bmp_str in bmp_list:
                        if not isinstance(bmp_str, str):
                            if isinstance(bmp_str, (int, float)):
                                try:
                                    if isinstance(bmp_str, int) and 0 <= bmp_str < len(self.monthly_obj.BMP_TYPES):
                                        bmp_str = self.monthly_obj.BMP_TYPES[bmp_str]
                                    else:
                                        print(f"Warning: Skipping non-string BMP in watershed {watershed_idx}: {bmp_str} (type: {type(bmp_str)})")
                                        continue
                                except:
                                    print(f"Warning: Skipping non-string BMP in watershed {watershed_idx}: {bmp_str} (type: {type(bmp_str)})")
                                    continue
                            else:
                                print(f"Warning: Skipping non-string BMP in watershed {watershed_idx}: {bmp_str} (type: {type(bmp_str)})")
                                continue
                        if '(' in bmp_str and 'start=' in bmp_str:
                            bmp_name = bmp_str.split('(')[0]
                            start_day_str = bmp_str.split('start=')[1].split(')')[0]
                            start_day = int(start_day_str)
                            
                            if start_day not in day_indices:
                                continue
                            
                            if bmp_name in self.monthly_obj.MANAGEMENT_BMP_TYPES:
                                start_pos = day_indices.index(start_day) if start_day in day_indices else len(day_indices)
                                if day_pos >= start_pos:
                                    eff = self.monthly_obj.MANAGEMENT_EFFICIENCIES[bmp_name][watershed_idx]
                                    daily_E[watershed_idx] *= (1 - eff)
        
        for watershed_idx in range(self.nws):
            if watershed_idx in self.monthly_obj.watershed_bmp_index_map:
                annual_bmps = self.monthly_obj.watershed_bmp_index_map[watershed_idx]
                for bmp_idx, annual_bmp in enumerate(annual_bmps):
                    if annual_bmp in self.monthly_obj.annual_to_monthly_bmps:
                        monthly_options = self.monthly_obj.annual_to_monthly_bmps[annual_bmp]
                        if len(monthly_options) > 0:
                            selected_monthly_bmp = None
                            if watershed_idx in self.monthly_bmp_implementation:
                                for bmp in self.monthly_bmp_implementation[watershed_idx]:
                                    if bmp in monthly_options:
                                        selected_monthly_bmp = bmp
                                        break
                            
                            if selected_monthly_bmp is None:
                                selected_monthly_bmp = monthly_options[0]
                            
                            current_day_E = daily_E.reshape(1, -1)
                            reduction_efficiency = self.monthly_obj.calculate_reduction(
                                watershed_idx, selected_monthly_bmp, current_day_E
                            )
                            
                            daily_E[watershed_idx] *= (1 - reduction_efficiency)
        
        return daily_E, daily_cost, daily_bmp_impl
    
    def obj(self, pop, day):
        
        H = self.H
        nws = self.nws
        eps = self.eps
        contributions = np.zeros(np.size(pop, 0))
        bmp_implementations = [{} for _ in range(np.size(pop, 0))]
        costs = np.zeros(np.size(pop, 0))
        
        for i in range(np.size(pop, 0)):
            daily_E, daily_cost, bmp_impl = self.translation(pop[i], day)
           
            E = daily_E.reshape(1, -1)
            z = self.HnVE(H, self.rawR[:, 0], E, nws, eps)
            contributions[i] = np.sum(z[:, 0])  
            costs[i] = daily_cost
            bmp_implementations[i] = bmp_impl
        
        return contributions, costs, bmp_implementations


class NSGA2_Daily:
    def __init__(self, obj, pop_size=50, n_gen=100, crossover_rate=0.9, mutation_rate=0.1):
        self.obj = obj
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
    
    def initialize_population(self):
       
        num_daily_bmps = len(self.obj.DAILY_BMP_TYPES)

        prob = self.obj.daily_bmp_prob.get(self.obj.period_name, 0.5)

        pop = (np.random.rand(self.pop_size, self.obj.nws, num_daily_bmps) < prob).astype(int)
        
        if len(self.obj.DR_BMPs) > 0:
            dr_indices = [self.obj.DAILY_BMP_TYPES.index(bmp) for bmp in self.obj.DR_BMPs if bmp in self.obj.DAILY_BMP_TYPES]
            for i in range(self.pop_size):
                for watershed_idx in range(self.obj.nws):
                    selected_dr = [idx for idx in dr_indices if pop[i, watershed_idx, idx] == 1]
                    if len(selected_dr) > 1:
                        keep_idx = np.random.choice(selected_dr)
                        for idx in dr_indices:
                            if idx != keep_idx:
                                pop[i, watershed_idx, idx] = 0
        
        return pop
    
    def evaluate_population(self, pop, day):
        contributions, costs, bmp_implementations = self.obj.obj(pop, day)
        return contributions, costs, bmp_implementations
    
    def non_dominated_sort(self, pop, costs, contributions, constraint_threshold):
        n = len(pop)
        fronts = []
        domination_count = np.zeros(n)
        dominated_solutions = [[] for _ in range(n)]
        rank = np.zeros(n)

        feasible = contributions < constraint_threshold
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    if feasible[i] and not feasible[j]:
                        dominated_solutions[i].append(j)
                    elif feasible[j] and not feasible[i]:
                        domination_count[i] += 1
                    elif feasible[i] == feasible[j]:
                        if (costs[i] <= costs[j] and contributions[i] <= contributions[j]) and \
                           (costs[i] < costs[j] or contributions[i] < contributions[j]):
                            dominated_solutions[i].append(j)
                        elif (costs[j] <= costs[i] and contributions[j] <= contributions[i]) and \
                             (costs[j] < costs[i] or contributions[j] < contributions[i]):
                            domination_count[i] += 1
        
        front = 0
        current_front = [i for i in range(n) if domination_count[i] == 0]
        
        while current_front:
            fronts.append(current_front)
            next_front = []
            for u in current_front:
                rank[u] = front
                for v in dominated_solutions[u]:
                    domination_count[v] -= 1
                    if domination_count[v] == 0:
                        next_front.append(v)
            front += 1
            current_front = next_front
        
        return fronts, rank
    
    def crossover(self, parent1, parent2):
        if np.random.rand() < self.crossover_rate:
            point = np.random.randint(1, parent1.size)
            child1 = np.concatenate((parent1.flatten()[:point], parent2.flatten()[point:])).reshape(parent1.shape)
            child2 = np.concatenate((parent2.flatten()[:point], parent1.flatten()[point:])).reshape(parent2.shape)
            return child1, child2
        return parent1, parent2
    
    def mutate(self, individual):
        if np.random.rand() < self.mutation_rate:
            point = np.random.randint(individual.size)
            individual_flat = individual.flatten()
            
            num_daily_bmps = len(self.obj.DAILY_BMP_TYPES)
            watershed_idx = point // num_daily_bmps
            bmp_idx = point % num_daily_bmps
            daily_bmp = self.obj.DAILY_BMP_TYPES[bmp_idx]
            
            if individual_flat[point] == 0 and daily_bmp in self.obj.DR_BMPs:
                dr_indices = [self.obj.DAILY_BMP_TYPES.index(bmp) for bmp in self.obj.DR_BMPs if bmp in self.obj.DAILY_BMP_TYPES]
                for dr_idx in dr_indices:
                    if dr_idx != bmp_idx:
                        individual_flat[watershed_idx * num_daily_bmps + dr_idx] = 0
            
            individual_flat[point] = 1 - individual_flat[point]
            return individual_flat.reshape(individual.shape)
        return individual
    
    def optimize_single_day(self, day, constraint_value):

        pop = self.initialize_population()
        
        pareto_solutions = []
        pareto_costs = []
        pareto_contributions = []
        pareto_bmp_implementations = []
        
        for gen, pop, fronts, scores in evolve(
                self, pop, lambda p: self.evaluate_population(p, day), constraint_value):
            contributions, costs, bmp_implementations = scores
            if fronts:
                first_front = fronts[0]
                for idx in first_front:
                    if (costs[idx], contributions[idx]) in zip(pareto_costs, pareto_contributions):
                        continue
                    is_dominated = False
                    for i in range(len(pareto_solutions)):
                        if (pareto_costs[i] <= costs[idx] and 
                            pareto_contributions[i] <= contributions[idx] and
                            (pareto_costs[i] < costs[idx] or pareto_contributions[i] < contributions[idx])):
                            is_dominated = True
                            break
                    if not is_dominated:
                        to_remove = []
                        for i in range(len(pareto_solutions)):
                            if (costs[idx] <= pareto_costs[i] and 
                                contributions[idx] <= pareto_contributions[i] and
                                (costs[idx] < pareto_costs[i] or contributions[idx] < pareto_contributions[i])):
                                to_remove.append(i)
                        for i in reversed(to_remove):
                            pareto_solutions.pop(i)
                            pareto_costs.pop(i)
                            pareto_contributions.pop(i)
                            pareto_bmp_implementations.pop(i)
                        pareto_solutions.append(pop[idx])
                        pareto_costs.append(costs[idx])
                        pareto_contributions.append(contributions[idx])
                        pareto_bmp_implementations.append(bmp_implementations[idx])
        
        if pareto_solutions:
            feasible_mask = np.array(pareto_contributions) < constraint_value
            if np.any(feasible_mask):
                feasible_contributions = np.array(pareto_contributions)[feasible_mask]
                feasible_costs = np.array(pareto_costs)[feasible_mask]
                feasible_solutions = [pareto_solutions[i] for i in range(len(pareto_solutions)) if feasible_mask[i]]
                feasible_bmp_impls = [pareto_bmp_implementations[i] for i in range(len(pareto_bmp_implementations)) if feasible_mask[i]]
                
                best_idx = int(np.argmin(feasible_costs))
                
                return (feasible_solutions[best_idx], feasible_costs[best_idx], 
                       feasible_contributions[best_idx], feasible_bmp_impls[best_idx])
            else:
                best_idx = int(np.argmin(pareto_contributions))
                return (pareto_solutions[best_idx], pareto_costs[best_idx], 
                       pareto_contributions[best_idx], pareto_bmp_implementations[best_idx])
        else:
            return None, None, None, None


def print_monthly_results(period_results):
    print(f"\n{'='*70}")
    print("Summary of monthly-scale optimization configuration")
    print(f"{'='*70}\n")
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        result = period_results[period_name]
        best_solution = result['best_solution']
        best_cost = result['best_cost']
        best_contribution = result['best_contribution']
        best_bmp_impl = result['best_bmp_implementation']
        baseline_total = result['baseline_total']
        constraint_threshold = result['constraint_threshold']
        
        if best_solution is not None:
            reduction = baseline_total - best_contribution
            eff = reduction / (best_cost + 1e-9)
            is_feasible = best_contribution < constraint_threshold
            feasible_mark = "✓" if is_feasible else "✗"
            
            print(f"\n{period_name} category - Monthly-scale BMPs configuration:")
            print(f"  Constraint: Contribution after reduction < {constraint_threshold:.2f}")
            print(f"  Constraint satisfied: {feasible_mark} {'Yes' if is_feasible else 'No'}")
            print(f"  Baseline contribution: {baseline_total:.2f}")
            print(f"  Monthly-scale cost: {best_cost:.2f}")
            print(f"  Reduction: {reduction:.2f}")
            print(f"  Total contribution after reduction: {best_contribution:.2f}")
            print(f"  Unit cost reduction: {eff:.6f}")
            print(f"  BMPs configuration:")
            for i in range(nws):
                if i in best_bmp_impl and best_bmp_impl[i]:
                    print(f"    Subwatershed {i+1}: {', '.join(best_bmp_impl[i])}")
                else:
                    print(f"    Subwatershed {i+1}: None")
            print()


def save_results_to_excel(period_results, daily_results, monthly_feedback_results=None, monthly_obj=None, output_filename="optimization_results.xlsx"):
    
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    
    import os
    global_path = os.getcwd()
    
    wb = Workbook()
    

    if 'Sheet' in wb.sheetnames:
        wb.remove(wb['Sheet'])
    
    nws = monthly_obj.nws if monthly_obj else 30
    
    ws_monthly = wb.create_sheet("Monthly Optimization Results")
    ws_monthly.append(["Period", "Subwatershed ", "BMP configuration", "Monthly cost", "Post-reduction contribution", "Baseline contribution", "Reduction", "Reduction per unit cost", "Constraint satisfied"])
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        result = period_results[period_name]
        best_cost = result['best_cost']
        best_contribution = result['best_contribution']
        best_bmp_impl = result['best_bmp_implementation']
        baseline_total = result['baseline_total']
        constraint_threshold = result['constraint_threshold']
        
        if result['best_solution'] is not None:
            reduction = baseline_total - best_contribution
            eff = reduction / (best_cost + 1e-9)
            is_feasible = "Yes" if best_contribution < constraint_threshold else "No"
            
            for i in range(nws):
                bmp_str = ', '.join(best_bmp_impl[i]) if i in best_bmp_impl and best_bmp_impl[i] else "None"
                ws_monthly.append([
                    period_name,
                    f"Subwatershed  {i+1}",
                    bmp_str,
                    best_cost if i == 0 else "", 
                    best_contribution if i == 0 else "",
                    baseline_total if i == 0 else "",
                    reduction if i == 0 else "",
                    eff if i == 0 else "",
                    is_feasible if i == 0 else ""
                ])
    

    ws_daily = wb.create_sheet("Daily Optimization Results")
    ws_daily.append(["Period", "Day", "Subwatershed ", "Daily BMP configuration", "Daily cost", "Contribution", "Constraint", "Constraint satisfied"])
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        if period_name not in daily_results:
            continue
        
        period_daily_results = daily_results[period_name]
        day_indices = get_period_day_indices(period_name)
        constraints = daily_results.get(period_name + '_constraints', None)
        
        for day in day_indices:
            if day not in period_daily_results or period_daily_results[day] is None:
                continue
            
            day_result = period_daily_results[day]
            if day_result['solution'] is None or day_result['cost'] is None:
                continue
            
            constraint_value = constraints[day] if constraints is not None else 0
            is_feasible = "Yes" if day_result['contribution'] < constraint_value else "No"
            
            for watershed_idx in range(nws):
                bmp_str = ""
                if day_result['bmp_implementation'] and watershed_idx in day_result['bmp_implementation']:
                    bmp_str = ', '.join(day_result['bmp_implementation'][watershed_idx])
                else:
                    bmp_str = "None"
                
                ws_daily.append([
                    period_name if watershed_idx == 0 else "",
                    day + 1 if watershed_idx == 0 else "",
                    f"Subwatershed  {watershed_idx+1}",
                    bmp_str,
                    day_result['cost'] if watershed_idx == 0 else "",
                    day_result['contribution'] if watershed_idx == 0 else "",
                    constraint_value if watershed_idx == 0 else "",
                    is_feasible if watershed_idx == 0 else ""
                ])

    period_incremental_costs = {}
    
    if monthly_feedback_results:
        for period_name in HYDROLOGICAL_PERIODS.keys():
            if period_name not in monthly_feedback_results:
                period_incremental_costs[period_name] = 0
                continue
            
            feedback_result = monthly_feedback_results[period_name]
            months = get_period_months(period_name)
            monthly_bmp_configs = feedback_result.get('monthly_bmp_configs', {})
            
            if not monthly_bmp_configs:
                period_incremental_costs[period_name] = 0
                continue
            
            final_monthly_eng_costs, final_monthly_mgmt_costs = calculate_final_monthly_costs_from_configs(
                monthly_bmp_configs, monthly_obj
            )
            
            total_incremental_cost = 0
            for month_idx, month in enumerate(months):
                current_eng_cost = final_monthly_eng_costs.get(month, 0)
                current_mgmt_cost = final_monthly_mgmt_costs.get(month, 0)
                if month_idx == 0:
                    prev_eng_cost = 0
                else:
                    prev_month = months[month_idx - 1]
                    prev_eng_cost = final_monthly_eng_costs.get(prev_month, 0)
                
                month_incremental_cost = (current_eng_cost - prev_eng_cost) + current_mgmt_cost
                total_incremental_cost += month_incremental_cost
            
            period_incremental_costs[period_name] = total_incremental_cost
    else:
        for period_name in HYDROLOGICAL_PERIODS.keys():
            period_incremental_costs[period_name] = 0
    
    ws_cost = wb.create_sheet("Cost Summary")
    ws_cost.append(["Period", "Monthly cost", "Daily cost", "Total cost"])
    
    total_monthly_cost = 0
    total_daily_cost = 0
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        monthly_cost = period_incremental_costs.get(period_name, 0)
        total_monthly_cost += monthly_cost
        
        period_daily_cost = 0
        if period_name in daily_results:
            for day in daily_results[period_name]:
                if daily_results[period_name][day] is not None and daily_results[period_name][day]['cost'] is not None:
                    period_daily_cost += daily_results[period_name][day]['cost']
            total_daily_cost += period_daily_cost
        
        ws_cost.append([period_name, monthly_cost, period_daily_cost, monthly_cost + period_daily_cost])
    
    ws_cost.append(["Total", total_monthly_cost, total_daily_cost, total_monthly_cost + total_daily_cost])
    
    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    
    ws_monthly_adjust = None
    if monthly_feedback_results:
        ws_monthly_adjust = wb.create_sheet("Monthly BMP Adjustments")
        ws_monthly_adjust.append(["Period", "Month", "Compliant", "Adjustment notes", "Adjusted BMPs", "Incremental cost"])
        
        for period_name in HYDROLOGICAL_PERIODS.keys():
            if period_name not in monthly_feedback_results:
                continue
            
            feedback_result = monthly_feedback_results[period_name]
            months = get_period_months(period_name)
            
            initial_bmp_impl = period_results[period_name]['best_bmp_implementation']
            
            final_monthly_bmps = feedback_result.get('final_monthly_bmps', {})
            monthly_incremental_costs = feedback_result.get('monthly_incremental_costs', {})
            monthly_bmp_configs = feedback_result.get('monthly_bmp_configs', {})
            adjustment_triggered_months = feedback_result.get('adjustment_triggered_months', set())
            
            final_monthly_eng_costs, final_monthly_mgmt_costs = calculate_final_monthly_costs_from_configs(
                monthly_bmp_configs, monthly_obj
            )
            
            daily_constraints = daily_results.get(period_name + '_constraints', np.zeros(365))
            
            prev_month_config = None
            
            for month_idx, month in enumerate(months):
                exceedance_prob, total_days, exceedance_days = evaluate_month_exceedance_probability(
                    daily_results.get(period_name, {}), period_name, month, daily_constraints
                )
                is_meet_standard = exceedance_prob <= 0.2
                
                month_bmp_config = monthly_bmp_configs.get(month, {})
                if not isinstance(month_bmp_config, dict):
                    month_bmp_config = {}
                
                month_was_adjusted = False
                if month in adjustment_triggered_months:
                    month_was_adjusted = True
                else:
                    for prev_month in months:
                        if prev_month >= month:
                            break
                        if prev_month in adjustment_triggered_months:
                            month_was_adjusted = True
                            break
                
                if month_idx == 0:
                    base_month_bmps = initial_bmp_impl
                    base_month_name = "Initial"
                else:
                    if prev_month_config is not None:
                        base_month_bmps = prev_month_config
                        base_month_name = f"Month {months[month_idx-1]}"
                    else:
                        base_month_bmps = initial_bmp_impl
                        base_month_name = "Initial"
                incremental_cost = 0
                if monthly_obj is not None:
                    current_eng_cost = final_monthly_eng_costs.get(month, 0)
                    current_mgmt_cost = final_monthly_mgmt_costs.get(month, 0)
                    
                    if month_idx == 0:
                        prev_eng_cost = 0
                    else:
                        prev_month = months[month_idx - 1]
                        prev_eng_cost = final_monthly_eng_costs.get(prev_month, 0)
                    
                    incremental_cost = (current_eng_cost - prev_eng_cost) + current_mgmt_cost
                
                has_adjustment = False
                adjusted_bmps_list = []

                debug_info_list = []
                
                for watershed_idx in range(nws):
                    base_bmps = base_month_bmps.get(watershed_idx, [])
                    final_bmps = month_bmp_config.get(watershed_idx, [])
                    
                    if not isinstance(base_bmps, list):
                        base_bmps = []
                    if not isinstance(final_bmps, list):
                        final_bmps = []
                
                    base_eng_bmps = [b for b in base_bmps if isinstance(b, str) and ('(' not in b or 'start=' not in b)]
                    final_eng_bmps = [b for b in final_bmps if isinstance(b, str) and ('(' not in b or 'start=' not in b)]
                    base_mgmt_bmps = [b for b in base_bmps if isinstance(b, str) and '(' in b and 'start=' in b]
                    final_mgmt_bmps = [b for b in final_bmps if isinstance(b, str) and '(' in b and 'start=' in b]
                    
                    base_eng_str = ", ".join(sorted(base_eng_bmps)) if base_eng_bmps else "None"
                    final_eng_str = ", ".join(sorted(final_eng_bmps)) if final_eng_bmps else "None"
                    base_mgmt_str = ", ".join(sorted(base_mgmt_bmps)) if base_mgmt_bmps else "None"
                    final_mgmt_str = ", ".join(sorted(final_mgmt_bmps)) if final_mgmt_bmps else "None"
                    is_same = base_eng_bmps == final_eng_bmps
                    detected_change = False
                    change_detail = ""
                    
                    if base_eng_bmps != final_eng_bmps:
                        detected_change = True
                        has_adjustment = True
                        
                        if monthly_obj is not None:
                            for final_bmp in final_eng_bmps:
                                base_bmp = None
                                monthly_opts = None
                                for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                    if final_bmp in opts:
                                        monthly_opts = opts
                                        for base_b in base_eng_bmps:
                                            if base_b in opts:
                                                base_bmp = base_b
                                                break
                                        if base_bmp:
                                            break
                                
                                if base_bmp and base_bmp != final_bmp and monthly_opts:
                                    old_idx = monthly_opts.index(base_bmp)
                                    new_idx = monthly_opts.index(final_bmp)
                                    if new_idx > old_idx:  
                                        change_detail = f"{base_bmp}→{final_bmp}"
                                        adjusted_bmps_list.append(f"Subwatershed {watershed_idx+1}: {base_bmp}→{final_bmp}")
                                    elif new_idx < old_idx:
                                        change_detail = f"{base_bmp}→{final_bmp}(downgrade; not recorded)"
                                    else:
                                        change_detail = f"{base_bmp}→{final_bmp}(same level)"
                            for final_bmp in final_eng_bmps:
                                if final_bmp not in base_eng_bmps:
                                    found_in_base = False
                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if final_bmp in opts:
                                            for base_b in base_eng_bmps:
                                                if base_b in opts:
                                                    found_in_base = True
                                                    break
                                            if found_in_base:
                                                break
                                    if not found_in_base:
                                        if change_detail:
                                            change_detail += "; "
                                        change_detail += f"Added {final_bmp}"
                                        adjusted_bmps_list.append(f"Subwatershed {watershed_idx+1}: Added {final_bmp}")
                        for base_bmp in base_eng_bmps:
                            if base_bmp not in final_eng_bmps:
                                found_in_final = False
                                if monthly_obj is not None:
                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if base_bmp in opts:
                                            for final_b in final_eng_bmps:
                                                if final_b in opts:
                                                    found_in_final = True
                                                    break
                                            if found_in_final:
                                                break
                                if not found_in_final:
                                    if change_detail:
                                        change_detail += "; "
                                    change_detail += f"Removed {base_bmp}"
                                    adjusted_bmps_list.append(f"Subwatershed {watershed_idx+1}: Removed {base_bmp}")
                        
                        if not change_detail:
                            base_set = set(base_eng_bmps)
                            final_set = set(final_eng_bmps)
                            added = final_set - base_set
                            removed = base_set - final_set
                            if added:
                                change_detail = f"Added : {', '.join(sorted(added))}"
                            if removed:
                                if change_detail:
                                    change_detail += "; "
                                change_detail += f"Removed : {', '.join(sorted(removed))}"
                    
                    debug_info_list.append({
                        'watershed_idx': watershed_idx,
                        'base_eng_str': base_eng_str,
                        'final_eng_str': final_eng_str,
                        'is_same': is_same,
                        'detected_change': detected_change,
                        'change_detail': change_detail if change_detail else "None",
                        'base_mgmt_str': base_mgmt_str,
                        'final_mgmt_str': final_mgmt_str
                    })
                    
                    base_mgmt_set = set(base_mgmt_bmps)
                    final_mgmt_set = set(final_mgmt_bmps)
                    added_mgmt_bmps = final_mgmt_set - base_mgmt_set
                    
                    if added_mgmt_bmps:
                        has_adjustment = True
                        for mgmt_bmp_str in added_mgmt_bmps:
                            if '(' in mgmt_bmp_str and 'start=' in mgmt_bmp_str:
                                mgmt_bmp_name = mgmt_bmp_str.split('(')[0]
                                start_day_str = mgmt_bmp_str.split('start=')[1].split(')')[0]
                                adjusted_bmps_list.append(f"Subwatershed {watershed_idx+1}: Added {mgmt_bmp_name}(start={start_day_str})")
                
                prev_month_config = month_bmp_config.copy()
                
                is_current_month_triggered = month in adjustment_triggered_months
                
                if is_meet_standard:
                    if has_adjustment and month_was_adjusted:
                        if is_current_month_triggered:
                            adjustment_note = f"Compliant (adjusted; triggered by month {month}; subsequent months optimized)"
                        else:
                            prev_triggered = [m for m in months if m < month and m in adjustment_triggered_months]
                            if prev_triggered:
                                adjustment_note = f"Compliant (adjusted; triggered by month {max(prev_triggered)}; implemented at the start of month {month})"
                            else:
                                adjustment_note = "Compliant (adjusted)"
                        adjusted_bmps_str = "; ".join(adjusted_bmps_list) if adjusted_bmps_list else "None"
                    else:
                        adjustment_note = "Compliant; no adjustment"
                        adjusted_bmps_str = "None"
                else:
                    if month_was_adjusted and has_adjustment:
                        if is_current_month_triggered:
                            adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered in month {month}; subsequent months optimized"
                        else:
                            prev_triggered = [m for m in months if m < month and m in adjustment_triggered_months]
                            if prev_triggered:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered by month {max(prev_triggered)}; implemented at the start of month {month}"
                            else:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); adjusted"
                        adjusted_bmps_str = "; ".join(adjusted_bmps_list) if adjusted_bmps_list else "None"
                    elif month_was_adjusted:
                        if is_current_month_triggered:
                            adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered in month {month}, but BMPs unchanged"
                        else:
                            prev_triggered = [m for m in months if m < month and m in adjustment_triggered_months]
                            if prev_triggered:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered by month {max(prev_triggered)}, but month {month} BMPs unchanged"
                            else:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); adjustment triggered, but BMPs unchanged"
                        adjusted_bmps_str = "None"
                    else:
                        if has_adjustment:
                            prev_triggered = [m for m in months if m < month and m in adjustment_triggered_months]
                            if prev_triggered:
                                if month == months[-1]:
                                    adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered by month {max(prev_triggered)}; month {month} adjusted (last month; no further adjustments)"
                                else:
                                    adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); triggered by month {max(prev_triggered)}; month {month} adjusted"
                            else:
                                if month == months[-1]:
                                    adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); adjusted (last month; no further adjustments)"
                                else:
                                    adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); adjusted"
                            adjusted_bmps_str = "; ".join(adjusted_bmps_list) if adjusted_bmps_list else "None"
                        else:
                            if month == months[-1]:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); no adjustment possible in the last month"
                            else:
                                adjustment_note = f"Exceedance ({exceedance_prob*100:.1f}% of days); no adjustment made"
                            adjusted_bmps_str = "None"
                
                ws_monthly_adjust.append([
                    period_name,
                    f"Month {month}",
                    "Yes" if is_meet_standard else "No",
                    adjustment_note,
                    adjusted_bmps_str,
                    incremental_cost
                ])
    
    ws_monthly_bmp_detail = None
    if monthly_feedback_results:
        ws_monthly_bmp_detail = wb.create_sheet("Monthly BMP Configurations")
        ws_monthly_bmp_detail.append(["Period", "Month", "Subwatershed ", "BMP configuration"])
        
        for period_name in HYDROLOGICAL_PERIODS.keys():
            if period_name not in monthly_feedback_results:
                continue
            
            feedback_result = monthly_feedback_results[period_name]
            months = get_period_months(period_name)
            monthly_bmp_configs = feedback_result.get('monthly_bmp_configs', {})
            
            for month in months:
                month_bmp_config = monthly_bmp_configs.get(month, {})
                if not isinstance(month_bmp_config, dict):
                    month_bmp_config = {}
                
                for watershed_idx in range(nws):
                    bmps = month_bmp_config.get(watershed_idx, [])
                    if not isinstance(bmps, list):
                        bmps = []
                    
                    bmp_str_list = []
                    seen_bmps = set() 
                    for b in bmps:
                        if isinstance(b, str):
                            if '(' in b and 'start=' in b:
                                mgmt_bmp_name = b.split('(')[0]
                                if mgmt_bmp_name not in seen_bmps:
                                    bmp_str_list.append(b)
                                    seen_bmps.add(mgmt_bmp_name)
                            else:
                                if b not in seen_bmps:
                                    bmp_str_list.append(b)
                                    seen_bmps.add(b)
                    bmp_str = ', '.join(bmp_str_list) if bmp_str_list else "None"
                    
                    ws_monthly_bmp_detail.append([
                        period_name if watershed_idx == 0 else "",  
                        f"Month {month}" if watershed_idx == 0 else "",  
                        f"Subwatershed  {watershed_idx+1}",
                        bmp_str
                    ])
    
    ws_cost_analysis = None
    if monthly_feedback_results:
        ws_cost_analysis = wb.create_sheet("Monthly Cost Analysis")
        
        ws_cost_analysis.append(["=" * 50])
        ws_cost_analysis.append(["Part 1: Initial monthly engineering and management BMP costs"])
        ws_cost_analysis.append(["=" * 50])
        ws_cost_analysis.append(["Period", "Month", "Engineering BMP cost", "Management BMP cost", "Total cost"])
        
        for period_name in HYDROLOGICAL_PERIODS.keys():
            if period_name not in period_results:
                continue
            
            initial_bmp_impl = period_results[period_name]['best_bmp_implementation']
            
            monthly_eng_costs, monthly_mgmt_costs = calculate_initial_monthly_costs_by_type(
                initial_bmp_impl, period_name, monthly_obj
            )
            
            months = get_period_months(period_name)
            for month in months:
                eng_cost = monthly_eng_costs.get(month, 0)
                mgmt_cost = monthly_mgmt_costs.get(month, 0)
                total_cost = eng_cost + mgmt_cost
                ws_cost_analysis.append([
                    period_name,
                    f"Month {month}",
                    eng_cost,
                    mgmt_cost,
                    total_cost
                ])
        
        ws_cost_analysis.append([])
        ws_cost_analysis.append(["=" * 50])
        ws_cost_analysis.append(["Part 2: Monthly costs recalculated from final results"])
        ws_cost_analysis.append(["=" * 50])
        ws_cost_analysis.append(["Period", "Month", "Engineering BMP cost", "Management BMP cost", "Total cost"])
        
        df_bmp_costs = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="BMP", engine='openpyxl')
        original_bmp_costs = {bmp: df_bmp_costs.iloc[-1, idx + 1] for idx, bmp in enumerate(BMP_TYPES)}
        
        try:
            df_mgmt = pd.read_excel(os.path.join(Path, "Liaohe.xlsx"), sheet_name="MANAGEMENT", engine='openpyxl')

            original_mgmt_costs = monthly_obj.MANAGEMENT_COSTS if monthly_obj else {}
        except:
            original_mgmt_costs = monthly_obj.MANAGEMENT_COSTS if monthly_obj else {}
        
        for period_name in HYDROLOGICAL_PERIODS.keys():
            if period_name not in monthly_feedback_results:
                continue
            
            feedback_result = monthly_feedback_results[period_name]
            monthly_bmp_configs = feedback_result.get('monthly_bmp_configs', {})
            
            if not monthly_bmp_configs:
                continue
            
            months = get_period_months(period_name)
            nws = monthly_obj.nws if monthly_obj else 30
            
            for month in months:
                month_eng_cost = 0
                month_mgmt_cost = 0
                
                month_bmp_config = monthly_bmp_configs.get(month, {})
                if not isinstance(month_bmp_config, dict):
                    month_bmp_config = {}
                
                for ws_idx in range(nws):
                    bmps = month_bmp_config.get(ws_idx, [])
                    if not isinstance(bmps, list):
                        bmps = []
                    
                    seen_bmps = set() 
                    
                    for bmp in bmps:
                        if not isinstance(bmp, str):
                            continue
                        
                        if '(' not in bmp or 'start=' not in bmp:
                            if bmp not in seen_bmps:
                                if bmp in original_bmp_costs:
                                    month_eng_cost += original_bmp_costs[bmp]
                                seen_bmps.add(bmp)
                        
                        else:
                            mgmt_bmp_name = bmp.split('(')[0]
                            if mgmt_bmp_name not in seen_bmps:
                                if mgmt_bmp_name in original_mgmt_costs and ws_idx < len(original_mgmt_costs[mgmt_bmp_name]):
                                    month_mgmt_cost += original_mgmt_costs[mgmt_bmp_name][ws_idx]
                                seen_bmps.add(mgmt_bmp_name)
                
                total_cost = month_eng_cost + month_mgmt_cost
                ws_cost_analysis.append([
                    period_name,
                    f"Month {month}",
                    month_eng_cost,
                    month_mgmt_cost,
                    total_cost
                ])
        
    ws_summary = None
    ws_daily_analysis = None
    
    ws_summary = wb.create_sheet("Contribution Exceedance Summary")
    ws_summary.append(["Item", "Period1", "Period2", "Period3", "Period4", "Month 1", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6", "Month 7", "Month 8", "Month 9", "Month 10", "Month 11", "Month 12"])
    
    row_data = ["Baseline contribution"]
    for period_name in ['Period1', 'Period2', 'Period3', 'Period4']:
        if period_name in period_results:
            baseline_total = period_results[period_name]['baseline_total']
            row_data.append(baseline_total)
        else:
            row_data.append("")
    if monthly_obj:
        for month in range(1, 13):
            month_contribution = 0
            for period_name in HYDROLOGICAL_PERIODS.keys():
                months = get_period_months(period_name)
                if month in months:
                    month_indices = get_month_day_indices(period_name)
                    if month in month_indices:
                        month_day_indices = month_indices[month]
                        month_daily_E = monthly_obj.daily_E[month_day_indices, :]
                        month_E = np.sum(month_daily_E, axis=0).reshape(1, -1)
                        z = monthly_obj.HnVE(monthly_obj.H, monthly_obj.rawR[:, 0], month_E, monthly_obj.nws, monthly_obj.eps)
                        month_contribution = np.sum(z[:, 0])
                    break
            row_data.append(month_contribution if month_contribution > 0 else "")
    else:
        for month in range(1, 13):
            row_data.append("")
    ws_summary.append(row_data)
    
    row_data = ["Baseline exceedance rate (%)"]
    for period_name in ['Period1', 'Period2', 'Period3', 'Period4']:
        row_data.append("")  
    if monthly_obj and daily_results:
        for month in range(1, 13):
            month_exceedance_prob = None
            for period_name in HYDROLOGICAL_PERIODS.keys():
                months = get_period_months(period_name)
                if month in months:
                    daily_constraints = daily_results.get(period_name + '_constraints', None)
                    if daily_constraints is not None:
                        month_indices = get_month_day_indices(period_name)
                        if month in month_indices:
                            month_day_indices = month_indices[month]
                            total_days = 0
                            exceedance_days = 0
                            for day in month_day_indices:
                                constraint_value = daily_constraints[day]
                                if constraint_value == 0:
                                    continue
                                total_days += 1
                                day_E = monthly_obj.daily_E[day, :].reshape(1, -1)
                                z = monthly_obj.HnVE(monthly_obj.H, monthly_obj.rawR[:, 0], day_E, monthly_obj.nws, monthly_obj.eps)
                                contribution = np.sum(z[:, 0])
                                if contribution >= constraint_value:
                                    exceedance_days += 1
                            if total_days > 0:
                                month_exceedance_prob = (exceedance_days / total_days) * 100
                    break
            row_data.append(month_exceedance_prob if month_exceedance_prob is not None else "")
    else:
        for month in range(1, 13):
            row_data.append("")
    ws_summary.append(row_data)
    
    row_data = ["Final optimized contribution"]
    for period_name in ['Period1', 'Period2', 'Period3', 'Period4']:
        if period_name in monthly_feedback_results:
            final_monthly_bmps = monthly_feedback_results[period_name].get('final_monthly_bmps', {})
            if final_monthly_bmps and monthly_obj:
                final_contribution = calculate_contribution_from_bmps(
                    final_monthly_bmps, period_name, monthly_obj, None
                )
                row_data.append(final_contribution)
            else:
                if period_name in period_results:
                    row_data.append(period_results[period_name]['best_contribution'])
                else:
                    row_data.append("")
        else:
            if period_name in period_results:
                row_data.append(period_results[period_name]['best_contribution'])
            else:
                row_data.append("")
    for month in range(1, 13):
        month_contribution = 0
        for period_name in HYDROLOGICAL_PERIODS.keys():
            months = get_period_months(period_name)
            if month in months:
                if period_name in daily_results:
                    period_daily_results = daily_results[period_name]
                    month_indices = get_month_day_indices(period_name)
                    if month in month_indices:
                        month_day_indices = month_indices[month]
                        for day in month_day_indices:
                            if day in period_daily_results and period_daily_results[day] is not None:
                                day_result = period_daily_results[day]
                                if day_result.get('contribution') is not None:
                                    month_contribution += day_result['contribution']
                break
        row_data.append(month_contribution if month_contribution > 0 else "")
    ws_summary.append(row_data)
    
    row_data = ["Final optimized exceedance rate (%)"]
    for period_name in ['Period1', 'Period2', 'Period3', 'Period4']:
        row_data.append("") 
    for month in range(1, 13):
        month_exceedance_prob = None
        for period_name in HYDROLOGICAL_PERIODS.keys():
            months = get_period_months(period_name)
            if month in months:
                if period_name in daily_results:
                    daily_constraints = daily_results.get(period_name + '_constraints', None)
                    if daily_constraints is not None:
                        exceedance_prob, _, _ = evaluate_month_exceedance_probability(
                            daily_results[period_name], period_name, month, daily_constraints
                        )
                        month_exceedance_prob = exceedance_prob * 100 
                break
        row_data.append(month_exceedance_prob if month_exceedance_prob is not None else "")
    ws_summary.append(row_data)
    
    if monthly_obj and daily_results:
        ws_daily_analysis = wb.create_sheet("Daily Load Compliance Analysis")
        ws_daily_analysis.append(["Day", "Baseline daily contribution", "Daily allowable load", "Final optimized daily contribution", 
                                  "Allowable load satisfied", "Indicator"])
        
        for day in range(365):
            day_num = day + 1  
            
            original_contribution = 0
            if day < len(monthly_obj.daily_E):
                day_E = monthly_obj.daily_E[day, :].reshape(1, -1)
                z = monthly_obj.HnVE(monthly_obj.H, monthly_obj.rawR[:, 0], day_E, monthly_obj.nws, monthly_obj.eps)
                original_contribution = np.sum(z[:, 0])
            
            daily_allowable_load = 0
            for period_name in HYDROLOGICAL_PERIODS.keys():
                day_indices = get_period_day_indices(period_name)
                if day in day_indices:
                    daily_constraints = daily_results.get(period_name + '_constraints', None)
                    if daily_constraints is not None:
                        daily_allowable_load = daily_constraints[day]
                    break
            
            optimized_contribution = None
            is_feasible = ""
            indicator_value = None
            
            for period_name in HYDROLOGICAL_PERIODS.keys():
                day_indices = get_period_day_indices(period_name)
                if day in day_indices:
                    period_daily_results = daily_results.get(period_name, {})
                    if day in period_daily_results and period_daily_results[day] is not None:
                        day_result = period_daily_results[day]
                        if day_result.get('contribution') is not None:
                            optimized_contribution = day_result['contribution']
                            
                            if daily_allowable_load > 0:  
                                if optimized_contribution < daily_allowable_load:
                                    is_feasible = "Yes"
                                    indicator_value = (daily_allowable_load - optimized_contribution) / daily_allowable_load
                                else:
                                    is_feasible = "No"
                                    indicator_value = (optimized_contribution - daily_allowable_load) / optimized_contribution
                            else:
                                is_feasible = "No rainfall"
                                indicator_value = None
                    break
            
            if optimized_contribution is None:
                is_feasible = "Not optimized"
                indicator_value = None
            
            ws_daily_analysis.append([
                day_num,
                original_contribution if original_contribution > 0 else "",
                daily_allowable_load if daily_allowable_load > 0 else "",
                optimized_contribution if optimized_contribution is not None else "",
                is_feasible,
                indicator_value if indicator_value is not None else ""
            ])
    
    sheets_to_style = [ws_monthly, ws_daily, ws_cost]
    if ws_monthly_adjust is not None:
        sheets_to_style.append(ws_monthly_adjust)
    if ws_monthly_bmp_detail is not None:
        sheets_to_style.append(ws_monthly_bmp_detail)
    if ws_cost_analysis is not None:
        sheets_to_style.append(ws_cost_analysis)
    if ws_summary is not None:
        sheets_to_style.append(ws_summary)
    if ws_daily_analysis is not None:
        sheets_to_style.append(ws_daily_analysis)
    
    for ws in sheets_to_style:
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
    

    output_path = os.path.join(global_path, output_filename)
    wb.save(output_path)
    print(f"\nOptimization results saved to: {output_path}")


def print_monthly_feedback_results(monthly_feedback_results, daily_results):
    print(f"\n{'='*70}")
    print("Summary of monthly-level optimization results (with feedback mechanism)")
    print(f"{'='*70}\n")
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        if period_name not in monthly_feedback_results:
            continue
        
        feedback_result = monthly_feedback_results[period_name]
        month_indices = get_month_day_indices(period_name)
        months = sorted(month_indices.keys())
        
        print(f"\n{period_name} hydrological period - Monthly-level results:")
        print(f"  Number of adjustments: {feedback_result['adjustment_count']}")
        
        for month in months:
            month_day_indices_list = month_indices[month]
            print(f"\n  Month {month}:")
            
            total_days = 0
            exceedance_days = 0
            total_daily_cost = 0
            total_contribution = 0
            
            constraints = daily_results.get(period_name + '_constraints', None)
            period_daily_results = daily_results.get(period_name, {})
            
            for day in month_day_indices_list:
                if constraints is not None and constraints[day] == 0:
                    continue
                
                total_days += 1
                if day in period_daily_results and period_daily_results[day] is not None:
                    day_result = period_daily_results[day]
                    if day_result.get('cost') is not None:
                        total_daily_cost += day_result['cost']
                        total_contribution += day_result.get('contribution', 0)
                        
                        constraint_value = constraints[day] if constraints is not None else 0
                        if day_result.get('contribution', 0) >= constraint_value:
                            exceedance_days += 1
            
            exceedance_prob = exceedance_days / total_days if total_days > 0 else 0
            incremental_cost = feedback_result['monthly_incremental_costs'].get(month, 0)
            
            print(f"    Total optimized days: {total_days}")
            print(f"    Exceedance days: {exceedance_days}")
            print(f"    Exceedance probability: {exceedance_prob*100:.2f}%")
            print(f"    Daily-scale cost: {total_daily_cost:.2f}")
            print(f"    Incremental cost: {incremental_cost:.2f}")
            print(f"    Total contribution: {total_contribution:.2f}")
        
        print()


def print_daily_results(daily_results):
    print(f"\n{'='*70}")
    print("Summary of daily-scale optimization configuration")
    print(f"{'='*70}\n")
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        if period_name not in daily_results:
            continue
        
        period_daily_results = daily_results[period_name]
        day_indices = get_period_day_indices(period_name)
        
        constraints = None
        if period_name + '_constraints' in daily_results:
            constraints = daily_results[period_name + '_constraints']
        
        total_daily_cost = 0
        days_with_measures = 0
        days_skipped = 0
        
        print(f"\n{period_name} hydrological period - Daily-scale measures configuration:")
        
        for day in day_indices:
            if day not in period_daily_results or period_daily_results[day] is None:
                days_skipped += 1
                continue
            
            day_result = period_daily_results[day]
            if day_result['solution'] is None or day_result['cost'] is None:
                days_skipped += 1
                continue
            
            days_with_measures += 1
            total_daily_cost += day_result['cost']
            
            constraint_value = constraints[day] if constraints is not None else 0
            
            is_feasible = day_result['contribution'] < constraint_value if constraint_value > 0 else True
            feasible_mark = "✓" if is_feasible else "✗"
            
            print(f"  Day {day+1} (Constraint value: {constraint_value:.2f}, Contribution: {day_result['contribution']:.2f}, {feasible_mark}):")
            print(f"    Daily-scale cost: {day_result['cost']:.2f}")
            if day_result['bmp_implementation']:
                for watershed_idx in range(nws):
                    if watershed_idx in day_result['bmp_implementation'] and day_result['bmp_implementation'][watershed_idx]:
                        print(f"      Subwatershed {watershed_idx+1}: {', '.join(day_result['bmp_implementation'][watershed_idx])}")
        
        print(f"\n  {period_name} hydrological period daily-scale optimization statistics:")
        print(f"    Total days: {len(day_indices)}")
        print(f"    Optimized days: {days_with_measures}")
        print(f"    Skipped days (no rainfall): {days_skipped}")
        print(f"    Daily-scale total cost: {total_daily_cost:.2f}")
        print()


if __name__ == "__main__":
    monthly_obj = MonthlyOBJ()
    nsga2_monthly = NSGA2_Monthly(
        monthly_obj,
        pop_size=MONTHLY_OPTIMIZATION_PARAMS['pop_size'],
        n_gen=MONTHLY_OPTIMIZATION_PARAMS['n_gen'],
        crossover_rate=MONTHLY_OPTIMIZATION_PARAMS['crossover_rate'],
        mutation_rate=MONTHLY_OPTIMIZATION_PARAMS['mutation_rate']
    )
    

    monthly_obj.allow_engineering_upgrade = False
    period_results = {}
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        print(f"\n{'='*70}")
        print(f"Starting optimization of {period_name} hydrological period")
        print(f"{'='*70}")
        baseline_total = np.sum(monthly_obj.period_E[period_name])
        constraint_threshold = baseline_total * 0.9
        monthly_obj.period_constraints[period_name] = constraint_threshold
        
        print(f"  Baseline contribution: {baseline_total:.2f}")
        print(f"  Initial constraint value (10% reduction): {constraint_threshold:.2f}")
        
        best_solution, best_cost, best_contribution, best_bmp_impl, \
        pareto_solutions, pareto_costs, pareto_contributions, \
        all_costs, all_contributions, _ = nsga2_monthly.optimize(period_name, constraint_threshold)
        
        period_results[period_name] = {
            'best_solution': best_solution,
            'best_cost': best_cost,
            'best_contribution': best_contribution,
            'best_bmp_implementation': best_bmp_impl,
            'pareto_solutions': pareto_solutions,
            'pareto_costs': pareto_costs,
            'pareto_contributions': pareto_contributions,
            'baseline_total': baseline_total,
            'all_costs': all_costs,
            'all_contributions': all_contributions,
            'constraint_threshold': constraint_threshold
        }
    
    monthly_obj.allow_engineering_upgrade = True
    
    print(f"\n{'='*70}")
    print("Optimization of all hydrological periods completed!")
    print(f"{'='*70}\n")
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        result = period_results[period_name]
        best_solution = result['best_solution']
        best_cost = result['best_cost']
        best_contribution = result['best_contribution']
        best_bmp_impl = result['best_bmp_implementation']
        baseline_total = result['baseline_total']
        constraint_threshold = result['constraint_threshold']
        if best_solution is not None:
            reduction = baseline_total - best_contribution
            eff = reduction / (best_cost + 1e-9)
            is_feasible = best_contribution < constraint_threshold
            feasible_mark = "✓" if is_feasible else "✗"
            
            print("\n" + "="*70)
            print(f"Pareto optimal solution with maximum unit cost reduction under constraint satisfaction - {period_name} hydrological period BMPs configuration")
            print("="*70)
            print(f"  Constraint: Contribution after reduction < {constraint_threshold:.2f}")
            print(f"  Constraint satisfied: {feasible_mark} {'Yes' if is_feasible else 'No'}")
            print(f"  Baseline contribution (no BMP): {baseline_total:.2f}")
            print(f"  Total cost: {best_cost:.2f}")
            print(f"  Reduction: {reduction:.2f}")
            print(f"  Total contribution after reduction: {best_contribution:.2f}")
            print(f"  Unit cost reduction: {eff:.6f}")
            print(f"\nBMPs configuration details:")
            for i in range(nws):
                if i in best_bmp_impl and best_bmp_impl[i]:
                    print(f"  Subwatershed {i+1} implemented BMPs: {', '.join(best_bmp_impl[i])}")
                else:
                    print(f"  Subwatershed {i+1} implemented BMPs: None")
            print("="*70)
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        result = period_results[period_name]
        best_solution = result['best_solution']
        best_cost = result['best_cost']
        best_contribution = result['best_contribution']
        pareto_costs = result['pareto_costs']
        pareto_contributions = result['pareto_contributions']
        baseline_total = result['baseline_total']
        constraint_threshold = result['constraint_threshold']
        all_costs = result['all_costs']
        all_contributions = result['all_contributions']
        
        if pareto_costs and pareto_contributions:
            sorted_indices = np.argsort(pareto_costs)
            sorted_costs = np.array([pareto_costs[i] for i in sorted_indices])
            sorted_contributions = np.array([pareto_contributions[i] for i in sorted_indices])
            
            plt.figure(figsize=(10, 7))
            
            if all_costs and all_contributions:
                plt.scatter(all_costs, all_contributions, c='blue', s=20, alpha=0.3,
                            edgecolors='none', label='All Solutions', zorder=1)
            
            if len(sorted_costs) >= 3:
                def log_func(x, a, b, c):
                    return a - b * np.log(x + c)
                
                x_smooth = np.linspace(sorted_costs.min(), sorted_costs.max(), 500)
                
                try:
                    a_init = np.max(sorted_contributions)
                    b_init = (np.max(sorted_contributions) - np.min(sorted_contributions)) / np.log((np.max(sorted_costs) + 1) / (np.min(sorted_costs) + 1) + 1e-10)
                    c_init = max(0, -np.min(sorted_costs) + 1)
                    bounds = ([0, 0, -np.min(sorted_costs) + 0.1], 
                             [np.inf, np.inf, np.inf])
                    
                    popt, _ = curve_fit(log_func, sorted_costs, sorted_contributions, 
                                      p0=[a_init, b_init, c_init], 
                                      bounds=bounds,
                                      maxfev=5000)
                    y_smooth = log_func(x_smooth, *popt)
                    
                    if np.any(np.diff(y_smooth) > 0):
                        popt[1] = abs(popt[1]) * 1.1
                        y_smooth = log_func(x_smooth, *popt)
                    
                    plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                            label='Pareto Front Curve (Log Fit)', zorder=2)
                    
                except Exception as e:
                    try:
                        from scipy.interpolate import PchipInterpolator
                        pchip = PchipInterpolator(sorted_costs, sorted_contributions)
                        y_smooth = pchip(x_smooth)
                        plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                                label='Pareto Front Curve', zorder=2)
                    except:
                        y_monotonic = np.array(sorted_contributions)
                        for i in range(len(y_monotonic) - 2, -1, -1):
                            if y_monotonic[i] < y_monotonic[i + 1]:
                                y_monotonic[i] = y_monotonic[i + 1]
                        f = interp1d(sorted_costs, y_monotonic, kind='linear', 
                                    fill_value='extrapolate', assume_sorted=True)
                        y_smooth = f(x_smooth)
                        for i in range(1, len(y_smooth)):
                            if y_smooth[i] > y_smooth[i-1]:
                                y_smooth[i] = y_smooth[i-1]
                        plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                                label='Pareto Front Curve', zorder=2)
            elif len(sorted_costs) == 2:
                f = interp1d(sorted_costs, sorted_contributions, kind='linear', 
                           fill_value='extrapolate', assume_sorted=True)
                x_smooth = np.linspace(sorted_costs.min(), sorted_costs.max(), 200)
                y_smooth = f(x_smooth)
                plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                        label='Pareto Front Curve', zorder=2)
            
            plt.scatter(sorted_costs, sorted_contributions, c='yellow', s=60, alpha=0.9,
                        edgecolors='goldenrod', linewidths=1.2,
                        label='Pareto Optimal Solutions', zorder=3)
            
            if best_solution is not None:
                reduction = baseline_total - best_contribution
                eff = reduction / (best_cost + 1e-9)
                is_feasible = best_contribution < constraint_threshold
                
                marker_color = 'green' if is_feasible else 'orange'
                edge_color = 'darkgreen' if is_feasible else 'darkorange'
                feasible_text = '(Feasible)' if is_feasible else '(Infeasible)'
                label_text = f'Best Cost-Effectiveness {feasible_text}\n(Reduction/Cost={eff:.6f})'
                
                plt.scatter(best_cost, best_contribution,
                            c=marker_color, s=300, marker='*', edgecolors=edge_color, linewidths=2.5,
                            label=label_text, zorder=5)
            
            plt.xlabel('Total Cost', fontsize=13, fontweight='bold')
            plt.ylabel('Total Contribution', fontsize=13, fontweight='bold')
            plt.title(f'Pareto Front Curve - {period_name} Period\n(Bi-objective Optimization: Minimize Cost vs Minimize Contribution)', 
                      fontsize=15, fontweight='bold', pad=20)
            plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            plt.legend(loc='best', fontsize=10, framealpha=0.9)
            
            plt.tight_layout()
            
            output_path = os.path.join(Path, f'Pareto_Front_{period_name}.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"\nPareto front curve saved to: {output_path}")
            
            plt.close()  
        else:
            print(f"\nWarning: No Pareto optimal solutions found for {period_name}, cannot plot Pareto front curve")
            
            if all_costs and all_contributions:
                plt.figure(figsize=(10, 7))
                plt.scatter(all_costs, all_contributions, c='blue', s=30, alpha=0.5, 
                            edgecolors='darkblue', linewidths=0.5, label='All Solutions', zorder=1)
                plt.xlabel('Total Cost', fontsize=13, fontweight='bold')
                plt.ylabel('Total Contribution', fontsize=13, fontweight='bold')
                plt.title(f'All Solutions - {period_name} Period\n(Bi-objective Optimization: Minimize Cost vs Minimize Contribution)', 
                          fontsize=15, fontweight='bold', pad=20)
                plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
                plt.legend(loc='best', fontsize=10, framealpha=0.9)
                plt.tight_layout()
                output_path = os.path.join(Path, f'All_Solutions_{period_name}.png')
                plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"All solutions plot saved to: {output_path}")
                plt.show()
    
    print(f"\n{'='*70}")
    print("Starting daily-scale optimization (with feedback mechanism)")
    print(f"{'='*70}\n")
    
    daily_results = {}
    monthly_feedback_results = {}  
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        print(f"\n{'='*70}")
        print(f"Starting optimization of daily-scale measures for {period_name} hydrological period (with feedback mechanism)")
        print(f"{'='*70}")
        
        month_indices = get_month_day_indices(period_name)
        months = get_period_months(period_name)
        
        initial_monthly_bmp_impl = period_results[period_name]['best_bmp_implementation']
        current_monthly_bmp_impl = {month: initial_monthly_bmp_impl.copy() for month in months}
        baseline_total = period_results[period_name]['baseline_total']
        adjustment_count = 0  
        fixed_monthly_bmps = {}  
        monthly_incremental_costs = {month: 0 for month in months} 
        monthly_bmp_configs = {month: initial_monthly_bmp_impl.copy() for month in months} 
        adjustment_triggered_months = set() 

        max_bmp_levels = {month: {ws_idx: {} for ws_idx in range(nws)} for month in months}
        

        for month in months:
            for ws_idx in range(nws):
                bmps = current_monthly_bmp_impl[month].get(ws_idx, [])
                if not isinstance(bmps, list):
                    continue
                for bmp in bmps:
                    if not isinstance(bmp, str) or ('(' in bmp and 'start=' in bmp):
                        continue  

                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                        if bmp in opts:
                            bmp_idx = opts.index(bmp)
                            if ann_bmp not in max_bmp_levels[month][ws_idx]:
                                max_bmp_levels[month][ws_idx][ann_bmp] = bmp_idx
                            else:
                                max_bmp_levels[month][ws_idx][ann_bmp] = max(
                                    max_bmp_levels[month][ws_idx][ann_bmp], bmp_idx
                                )
                            break

        optimization_monthly_costs = {}
        

        optimization_bmp_configs = {}
        

        optimization_results = {}
        

        first_optimization_costs = calculate_monthly_costs_from_bmps(
            current_monthly_bmp_impl, months, monthly_obj
        )
        optimization_monthly_costs[0] = first_optimization_costs.copy()

        optimization_bmp_configs[0] = {m: current_monthly_bmp_impl[m].copy() for m in months}

        first_contribution = period_results[period_name]['best_contribution']
        first_cost = period_results[period_name]['best_cost']
        optimization_results[0] = {
            'cost': first_cost if first_cost is not None else 0,
            'contribution': first_contribution if first_contribution is not None else 0,
            'triggered_month': None
        }
        

        daily_results[period_name] = {}
        

        for month_idx, month in enumerate(months):
            print(f"\n--- Processing month {month} ---")
            


            combined_monthly_bmp_impl = {}
            for prev_month_idx in range(month_idx + 1):
                prev_month = months[prev_month_idx]
                if prev_month in current_monthly_bmp_impl:
                    for watershed_idx in range(nws):
                        if watershed_idx not in combined_monthly_bmp_impl:
                            combined_monthly_bmp_impl[watershed_idx] = []
                        

                        month_bmp_config = current_monthly_bmp_impl.get(prev_month, {})
                        

                        if not isinstance(month_bmp_config, dict):
                            print(f"Warning: current_monthly_bmp_impl[{prev_month}] is not a dict, type: {type(month_bmp_config)}, skipping")
                            continue
                        
                        if watershed_idx in month_bmp_config:

                            bmp_list = month_bmp_config[watershed_idx]
                            

                            if isinstance(bmp_list, dict):


                                if watershed_idx in bmp_list:
                                    bmp_list = bmp_list[watershed_idx]
                                else:

                                    all_bmps = []
                                    for ws_idx, ws_bmps in bmp_list.items():
                                        if isinstance(ws_bmps, list):
                                            all_bmps.extend(ws_bmps)
                                    bmp_list = all_bmps
                            

                            if isinstance(bmp_list, list):
                                for bmp in bmp_list:

                                    if not isinstance(bmp, str):

                                        if isinstance(bmp, (int, float)):

                                            try:
                                                if isinstance(bmp, int) and 0 <= bmp < len(monthly_obj.BMP_TYPES):
                                                    bmp = monthly_obj.BMP_TYPES[bmp]
                                                else:
                                                    print(f"Warning: Skipping non-string BMP in month {prev_month}, watershed {watershed_idx}: {bmp} (type: {type(bmp)})")
                                                    continue
                                            except:
                                                print(f"Warning: Skipping non-string BMP in month {prev_month}, watershed {watershed_idx}: {bmp} (type: {type(bmp)})")
                                                continue
                                        else:
                                            print(f"Warning: Skipping non-string BMP in month {prev_month}, watershed {watershed_idx}: {bmp} (type: {type(bmp)})")
                                            continue

                                    if bmp not in combined_monthly_bmp_impl[watershed_idx]:
                                        combined_monthly_bmp_impl[watershed_idx].append(bmp)
                            else:
                                print(f"Warning: current_monthly_bmp_impl[{prev_month}][{watershed_idx}] is not a list, type: {type(bmp_list)}, value: {bmp_list}")
            
            daily_obj = DailyOBJ(monthly_obj, combined_monthly_bmp_impl, period_name)
            daily_results[period_name + '_constraints'] = daily_obj.daily_constraints
            

            month_day_indices = month_indices[month]
            day_indices = get_period_day_indices(period_name)
            

            nsga2_daily = NSGA2_Daily(
                daily_obj,
                pop_size=DAILY_OPTIMIZATION_PARAMS['pop_size'],
                n_gen=DAILY_OPTIMIZATION_PARAMS['n_gen'],
                crossover_rate=DAILY_OPTIMIZATION_PARAMS['crossover_rate'],
                mutation_rate=DAILY_OPTIMIZATION_PARAMS['mutation_rate']
            )
            

            for day in month_day_indices:
                if day not in day_indices:
                    continue
                
                constraint_value = daily_obj.daily_constraints[day]
                
                if constraint_value == 0:

                    daily_results[period_name][day] = None
                    continue
                

                print(f"  Optimizing day {day+1} (constraint value: {constraint_value:.2f})...", end=' ')
                best_solution, best_cost, best_contribution, best_bmp_impl = \
                    nsga2_daily.optimize_single_day(day, constraint_value)
                
                if best_solution is not None:
                    is_feasible = best_contribution < constraint_value
                    feasible_mark = "✓" if is_feasible else "✗"
                    print(f"Completed {feasible_mark} (Contribution: {best_contribution:.2f}, Cost: {best_cost:.2f})")
                else:
                    print("No feasible solution found")
                
                daily_results[period_name][day] = {
                    'solution': best_solution,
                    'cost': best_cost,
                    'contribution': best_contribution,
                    'bmp_implementation': best_bmp_impl
                }
            

            exceedance_prob, total_days, exceedance_days = evaluate_month_exceedance_probability(
                daily_results[period_name], period_name, month, daily_obj.daily_constraints
            )
            
            print(f"\nMonth {month} evaluation results:")
            print(f"  Total optimized days: {total_days}")
            print(f"  Exceedance days: {exceedance_days}")
            print(f"  Exceedance probability: {exceedance_prob*100:.2f}%")
            



            month_indices = get_month_day_indices(period_name)
            month_day_indices = month_indices.get(month, [])
            
            filtered_month_bmps = {}
            for ws, bmps in current_monthly_bmp_impl[month].items():
                if not isinstance(bmps, list):
                    filtered_month_bmps[ws] = []
                    continue
                
                filtered_bmps = []
                for bmp in bmps:
                    if not isinstance(bmp, str):
                        continue

                    if '(' not in bmp or 'start=' not in bmp:
                        filtered_bmps.append(bmp)
                    else:

                        try:
                            start_day_str = bmp.split('start=')[1].split(')')[0]
                            start_day = int(start_day_str)
                            if start_day in month_day_indices:
                                filtered_bmps.append(bmp)
                        except (ValueError, IndexError):

                            continue
                
                filtered_month_bmps[ws] = filtered_bmps
            

            monthly_bmp_configs[month] = filtered_month_bmps
            

            if exceedance_prob <= 0.2:

                if month not in fixed_monthly_bmps:
                    fixed_monthly_bmps[month] = {ws: bmps.copy() if isinstance(bmps, list) else [] 
                                                for ws, bmps in current_monthly_bmp_impl[month].items()}
                    print(f"  Feasible, fixing month {month} BMP configuration")
                    


                    for future_month_idx in range(month_idx + 1, len(months)):
                        future_month = months[future_month_idx]

                        if future_month not in fixed_monthly_bmps:

                            current_month_eng_bmps = {}
                            for ws_idx in range(nws):
                                current_month_eng_bmps[ws_idx] = [
                                    b for b in current_monthly_bmp_impl[month].get(ws_idx, [])
                                    if isinstance(b, str) and ('(' not in b or 'start=' not in b)
                                ]
                            


                            if future_month in current_monthly_bmp_impl:
                                future_month_bmps = current_monthly_bmp_impl[future_month]
                                updated_future_month_bmps = {}
                                for ws_idx in range(nws):
                                    updated_future_month_bmps[ws_idx] = []
                                    

                                    old_eng_bmps = []
                                    if isinstance(future_month_bmps.get(ws_idx, []), list):
                                        old_eng_bmps = [
                                            b for b in future_month_bmps.get(ws_idx, [])
                                            if isinstance(b, str) and ('(' not in b or 'start=' not in b)
                                        ]
                                    

                                    sync_eng_bmps = current_month_eng_bmps.get(ws_idx, [])
                                    


                                    old_bmps_by_type = {}
                                    for old_b in old_eng_bmps:
                                        if not isinstance(old_b, str):
                                            continue

                                        for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                            if old_b in opts:
                                                old_bmps_by_type[ann_bmp] = old_b
                                                break
                                    

                                    sync_bmps_by_type = {}
                                    for sync_b in sync_eng_bmps:
                                        if not isinstance(sync_b, str):
                                            continue

                                        for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                            if sync_b in opts:
                                                sync_bmps_by_type[ann_bmp] = sync_b
                                                break
                                    

                                    watershed_annual_bmps = monthly_obj.watershed_bmp_index_map.get(ws_idx, [])
                                    

                                    for ann_bmp in watershed_annual_bmps:
                                        if ann_bmp not in monthly_obj.annual_to_monthly_bmps:
                                            continue
                                        
                                        monthly_opts = monthly_obj.annual_to_monthly_bmps[ann_bmp]
                                        old_bmp = old_bmps_by_type.get(ann_bmp, None)
                                        sync_bmp = sync_bmps_by_type.get(ann_bmp, None)
                                        
                                        if old_bmp is None:

                                            if sync_bmp is not None:
                                                updated_future_month_bmps[ws_idx].append(sync_bmp)
                                            continue
                                        
                                        if sync_bmp is None:

                                            updated_future_month_bmps[ws_idx].append(old_bmp)
                                            continue
                                        

                                        old_idx = monthly_opts.index(old_bmp)
                                        sync_idx = monthly_opts.index(sync_bmp)
                                        

                                        max_idx = len(monthly_opts) - 1
                                        if old_idx >= max_idx:

                                            updated_future_month_bmps[ws_idx].append(old_bmp)
                                            continue
                                        

                                        if sync_idx < old_idx:

                                            updated_future_month_bmps[ws_idx].append(old_bmp)
                                        elif sync_idx == old_idx:

                                            updated_future_month_bmps[ws_idx].append(sync_bmp)
                                        else:

                                            updated_future_month_bmps[ws_idx].append(sync_bmp)
                                    

                                    future_ws_bmps = future_month_bmps.get(ws_idx, [])
                                    if isinstance(future_ws_bmps, list):
                                        for bmp in future_ws_bmps:
                                            if isinstance(bmp, str) and '(' in bmp and 'start=' in bmp:

                                                updated_future_month_bmps[ws_idx].append(bmp)
                                    

                                    updated_future_month_bmps[ws_idx] = list(dict.fromkeys(updated_future_month_bmps[ws_idx]))
                                
                                current_monthly_bmp_impl[future_month] = updated_future_month_bmps
                                print(f"  Sync month {future_month} engineering BMPs to be consistent with month {month} (Prevention of downgrade applied)")
            

            if exceedance_prob > 0.2 and month_idx == 0:
                print(f"  Month 1 exceedance probability > 20%, performing engineering BMP upgrade...")
                

                old_first_month_bmps = current_monthly_bmp_impl[month].copy()
                

                upgraded_first_month_bmps = {}
                for watershed_idx in range(nws):
                    upgraded_first_month_bmps[watershed_idx] = []
                    old_bmps = old_first_month_bmps.get(watershed_idx, [])
                    

                    old_eng_bmps = [b for b in old_bmps if isinstance(b, str) and ('(' not in b or 'start=' not in b)]
                    old_mgmt_bmps = [b for b in old_bmps if isinstance(b, str) and '(' in b and 'start=' in b]
                    

                    watershed_annual_bmps = monthly_obj.watershed_bmp_index_map.get(watershed_idx, [])
                    

                    for ann_bmp in watershed_annual_bmps:
                        if ann_bmp not in monthly_obj.annual_to_monthly_bmps:
                            continue
                        
                        monthly_opts = monthly_obj.annual_to_monthly_bmps[ann_bmp]
                        

                        old_bmp = None
                        for eng_bmp in old_eng_bmps:
                            if eng_bmp in monthly_opts:
                                old_bmp = eng_bmp
                                break
                        
                        if old_bmp is None:
                            continue
                        

                        old_idx = monthly_opts.index(old_bmp)
                        max_idx = len(monthly_opts) - 1
                        

                        if old_idx >= max_idx:

                            upgraded_first_month_bmps[watershed_idx].append(old_bmp)
                            continue
                        

                        upgrade_probability = ENGINEERING_BMP_UPGRADE_PROBABILITY
                        if random.random() < upgrade_probability:

                            higher_indices = list(range(old_idx + 1, max_idx + 1))
                            if higher_indices:
                                selected_higher_idx = random.choice(higher_indices)
                                upgraded_bmp = monthly_opts[selected_higher_idx]
                                upgraded_first_month_bmps[watershed_idx].append(upgraded_bmp)
                            else:
                                upgraded_first_month_bmps[watershed_idx].append(old_bmp)
                        else:

                            upgraded_first_month_bmps[watershed_idx].append(old_bmp)
                    

                    upgraded_first_month_bmps[watershed_idx].extend(old_mgmt_bmps)

                    upgraded_first_month_bmps[watershed_idx] = list(dict.fromkeys(upgraded_first_month_bmps[watershed_idx]))
                

                current_monthly_bmp_impl[month] = upgraded_first_month_bmps
                print(f"  Engineering BMP upgrade for month 1 completed")
                

                for ws_idx in range(nws):
                    bmps = upgraded_first_month_bmps.get(ws_idx, [])
                    if not isinstance(bmps, list):
                        continue
                    for bmp in bmps:
                        if not isinstance(bmp, str) or ('(' in bmp and 'start=' in bmp):
                            continue

                        for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                            if bmp in opts:
                                bmp_idx = opts.index(bmp)

                                if ann_bmp not in max_bmp_levels[month][ws_idx]:
                                    max_bmp_levels[month][ws_idx][ann_bmp] = bmp_idx
                                else:
                                    max_bmp_levels[month][ws_idx][ann_bmp] = max(
                                        max_bmp_levels[month][ws_idx][ann_bmp], bmp_idx
                                    )
                                break
                


                combined_monthly_bmp_impl_upgraded = upgraded_first_month_bmps.copy()
                

                daily_obj_upgraded = DailyOBJ(monthly_obj, combined_monthly_bmp_impl_upgraded, period_name)
                

                nsga2_daily_upgraded = NSGA2_Daily(
                    daily_obj_upgraded,
                    pop_size=DAILY_OPTIMIZATION_PARAMS['pop_size'],
                    n_gen=DAILY_OPTIMIZATION_PARAMS['n_gen'],
                    crossover_rate=DAILY_OPTIMIZATION_PARAMS['crossover_rate'],
                    mutation_rate=DAILY_OPTIMIZATION_PARAMS['mutation_rate']
                )
                

                print(f"  Re-optimizing month 1 with upgraded configuration...")
                for day in month_day_indices:
                    if day not in day_indices:
                        continue
                    
                    constraint_value = daily_obj_upgraded.daily_constraints[day]
                    
                    if constraint_value == 0:

                        daily_results[period_name][day] = None
                        continue
                    

                    print(f"  Optimizing day {day+1} (constraint value:  {constraint_value:.2f})...", end=' ')
                    best_solution, best_cost, best_contribution, best_bmp_impl = \
                        nsga2_daily_upgraded.optimize_single_day(day, constraint_value)
                    
                    if best_solution is not None:
                        is_feasible = best_contribution < constraint_value
                        feasible_mark = "✓" if is_feasible else "✗"
                        print(f"Completed {feasible_mark} (Contribution: {best_contribution:.2f}, Cost: {best_cost:.2f})")
                    else:
                        print("No feasible solution found")
                    
                    daily_results[period_name][day] = {
                        'solution': best_solution,
                        'cost': best_cost,
                        'contribution': best_contribution,
                        'bmp_implementation': best_bmp_impl
                    }
                

                exceedance_prob_upgraded, total_days_upgraded, exceedance_days_upgraded = evaluate_month_exceedance_probability(
                    daily_results[period_name], period_name, month, daily_obj_upgraded.daily_constraints
                )
                
                print(f"\nMonth 1 evaluation results after upgrade:")
                print(f"  Total optimized days:  {total_days_upgraded}")
                print(f"  Exceedance days:  {exceedance_days_upgraded}")
                print(f"  Exceedance probability:  {exceedance_prob_upgraded*100:.2f}%")
                

                filtered_month_bmps_upgraded = {}
                for ws, bmps in upgraded_first_month_bmps.items():
                    if not isinstance(bmps, list):
                        filtered_month_bmps_upgraded[ws] = []
                        continue
                    
                    filtered_bmps = []
                    for bmp in bmps:
                        if not isinstance(bmp, str):
                            continue

                        if '(' not in bmp or 'start=' not in bmp:
                            filtered_bmps.append(bmp)
                        else:

                            try:
                                start_day_str = bmp.split('start=')[1].split(')')[0]
                                start_day = int(start_day_str)
                                if start_day in month_day_indices:
                                    filtered_bmps.append(bmp)
                            except (ValueError, IndexError):
                                continue
                    
                    filtered_month_bmps_upgraded[ws] = filtered_bmps
                
                monthly_bmp_configs[month] = filtered_month_bmps_upgraded
                

                fixed_monthly_bmps[month] = {ws: bmps.copy() if isinstance(bmps, list) else [] 
                                            for ws, bmps in upgraded_first_month_bmps.items()}
                print(f"  Fixing month 1 BMP configuration")
                

                for future_month_idx in range(month_idx + 1, len(months)):
                    future_month = months[future_month_idx]

                    if future_month not in fixed_monthly_bmps:

                        first_month_eng_bmps = {}
                        for ws_idx in range(nws):
                            first_month_eng_bmps[ws_idx] = [
                                b for b in upgraded_first_month_bmps.get(ws_idx, [])
                                if isinstance(b, str) and ('(' not in b or 'start=' not in b)
                            ]
                        


                        if future_month in current_monthly_bmp_impl:
                            future_month_bmps = current_monthly_bmp_impl[future_month]
                            updated_future_month_bmps = {}
                            for ws_idx in range(nws):
                                updated_future_month_bmps[ws_idx] = []
                                

                                old_eng_bmps = []
                                if isinstance(future_month_bmps.get(ws_idx, []), list):
                                    old_eng_bmps = [
                                        b for b in future_month_bmps.get(ws_idx, [])
                                        if isinstance(b, str) and ('(' not in b or 'start=' not in b)
                                    ]
                                

                                sync_eng_bmps = first_month_eng_bmps.get(ws_idx, [])
                                


                                old_bmps_by_type = {}
                                for old_b in old_eng_bmps:
                                    if not isinstance(old_b, str):
                                        continue

                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if old_b in opts:
                                            old_bmps_by_type[ann_bmp] = old_b
                                            break
                                

                                sync_bmps_by_type = {}
                                for sync_b in sync_eng_bmps:
                                    if not isinstance(sync_b, str):
                                        continue

                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if sync_b in opts:
                                            sync_bmps_by_type[ann_bmp] = sync_b
                                            break
                                

                                watershed_annual_bmps = monthly_obj.watershed_bmp_index_map.get(ws_idx, [])
                                

                                for ann_bmp in watershed_annual_bmps:
                                    if ann_bmp not in monthly_obj.annual_to_monthly_bmps:
                                        continue
                                    
                                    monthly_opts = monthly_obj.annual_to_monthly_bmps[ann_bmp]
                                    old_bmp = old_bmps_by_type.get(ann_bmp, None)
                                    sync_bmp = sync_bmps_by_type.get(ann_bmp, None)
                                    
                                    if old_bmp is None:

                                        if sync_bmp is not None:
                                            updated_future_month_bmps[ws_idx].append(sync_bmp)
                                        continue
                                    
                                    if sync_bmp is None:

                                        updated_future_month_bmps[ws_idx].append(old_bmp)
                                        continue
                                    

                                    old_idx = monthly_opts.index(old_bmp)
                                    sync_idx = monthly_opts.index(sync_bmp)
                                    

                                    max_level_idx = max_bmp_levels[future_month][ws_idx].get(ann_bmp, old_idx)
                                    

                                    max_idx = len(monthly_opts) - 1
                                    if max_level_idx >= max_idx:

                                        max_level_bmp = monthly_opts[max_level_idx]
                                        updated_future_month_bmps[ws_idx].append(max_level_bmp)
                                        continue
                                    

                                    if sync_idx < max_level_idx:

                                        max_level_bmp = monthly_opts[max_level_idx]
                                        updated_future_month_bmps[ws_idx].append(max_level_bmp)
                                    elif sync_idx == max_level_idx:

                                        updated_future_month_bmps[ws_idx].append(sync_bmp)
                                    else:

                                        updated_future_month_bmps[ws_idx].append(sync_bmp)

                                        max_bmp_levels[future_month][ws_idx][ann_bmp] = sync_idx
                                

                                future_ws_bmps = future_month_bmps.get(ws_idx, [])
                                if isinstance(future_ws_bmps, list):
                                    for bmp in future_ws_bmps:
                                        if isinstance(bmp, str) and '(' in bmp and 'start=' in bmp:

                                            updated_future_month_bmps[ws_idx].append(bmp)
                                

                                updated_future_month_bmps[ws_idx] = list(dict.fromkeys(updated_future_month_bmps[ws_idx]))
                            
                            current_monthly_bmp_impl[future_month] = updated_future_month_bmps
                            print(f"  Sync month {future_month} engineering BMPs to be consistent with month 1 (Prevention of downgrade applied)")
                            

                            for ws_idx in range(nws):
                                bmps = updated_future_month_bmps.get(ws_idx, [])
                                if not isinstance(bmps, list):
                                    continue
                                for bmp in bmps:
                                    if not isinstance(bmp, str) or ('(' in bmp and 'start=' in bmp):
                                        continue

                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if bmp in opts:
                                            bmp_idx = opts.index(bmp)

                                            if ann_bmp not in max_bmp_levels[future_month][ws_idx]:
                                                max_bmp_levels[future_month][ws_idx][ann_bmp] = bmp_idx
                                            else:
                                                max_bmp_levels[future_month][ws_idx][ann_bmp] = max(
                                                    max_bmp_levels[future_month][ws_idx][ann_bmp], bmp_idx
                                                )
                                            break
                

                continue
            

            if exceedance_prob > 0.2 and month_idx < len(months) - 1:
                print(f"  Exceedance probability > 20%, triggering adjustment mechanism...")
                adjustment_count += 1
                adjustment_triggered_months.add(month)
                triggered_month_for_this_adjustment = month
                

                fixed_monthly_bmps[month] = {ws: bmps.copy() if isinstance(bmps, list) else [] 
                                            for ws, bmps in current_monthly_bmp_impl[month].items()}
                

                reduction_rate = 0.1 + 0.1 * adjustment_count
                new_constraint = baseline_total * (1 - reduction_rate)
                monthly_obj.period_constraints[period_name] = new_constraint
                print(f"  New constraint value:  {new_constraint:.2f} (Reduction rate:  {reduction_rate*100:.1f}%)")
                

                next_month = months[month_idx + 1] if month_idx + 1 < len(months) else None
                if next_month is not None:
                    adjusted_prob = adjust_monthly_bmps_for_feedback(
                        monthly_obj, period_name, current_monthly_bmp_impl, adjustment_count, next_month
                    )
                    monthly_obj.management_prob[period_name] = adjusted_prob
                    print(f"  Management BMP probability adjusted to:  {adjusted_prob:.2f}")
                

                print(f"  Re-optimizing the entire hydrological period (fixing measures for previous months)...")
                best_solution_new, best_cost_new, best_contribution_new, best_bmp_impl_by_month_new, \
                _, _, _, _, _, _, monthly_costs_new = \
                    nsga2_monthly.optimize_by_month(period_name, new_constraint, fixed_monthly_bmps)
                
                if best_solution_new is not None:

                    old_monthly_bmp_impl = {m: current_monthly_bmp_impl[m].copy() for m in months}
                    


                    old_monthly_costs = {}
                    for m in months:
                        old_month_cost = 0
                        if m in old_monthly_bmp_impl:
                            for ws_idx in range(nws):
                                bmps = old_monthly_bmp_impl[m].get(ws_idx, [])
                                if not isinstance(bmps, list):
                                    bmps = []
                                for bmp in bmps:
                                    if isinstance(bmp, str):

                                        if '(' not in bmp or 'start=' not in bmp:
                                            if bmp in monthly_obj.BMP_COSTS:
                                                old_month_cost += monthly_obj.BMP_COSTS[bmp]

                                        else:
                                            mgmt_bmp_name = bmp.split('(')[0]
                                            if mgmt_bmp_name in monthly_obj.MANAGEMENT_COSTS:
                                                old_month_cost += monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][ws_idx]
                        old_monthly_costs[m] = old_month_cost
                    


                    first_unfixed_month = None
                    first_unfixed_eng_bmps = None
                    for month in months:
                        if month not in fixed_monthly_bmps:
                            first_unfixed_month = month
                            if first_unfixed_month in best_bmp_impl_by_month_new:
                                first_unfixed_bmps_raw = best_bmp_impl_by_month_new[first_unfixed_month]

                                if isinstance(first_unfixed_bmps_raw, dict):
                                    first_key = next(iter(first_unfixed_bmps_raw.keys())) if first_unfixed_bmps_raw else None
                                    if first_key is not None and isinstance(first_key, int) and 0 <= first_key < nws:
                                        first_unfixed_bmps = first_unfixed_bmps_raw
                                    elif first_unfixed_month in first_unfixed_bmps_raw and isinstance(first_unfixed_bmps_raw[first_unfixed_month], dict):
                                        first_unfixed_bmps = first_unfixed_bmps_raw[first_unfixed_month]
                                if first_unfixed_bmps:

                                    first_unfixed_eng_bmps = {}
                                    for ws_idx in range(nws):
                                        first_unfixed_eng_bmps[ws_idx] = [
                                            b for b in first_unfixed_bmps.get(ws_idx, [])
                                            if isinstance(b, str) and ('(' not in b or 'start=' not in b)
                                        ]
                            break
                    


                    unified_upgrade_decisions = {}
                    if first_unfixed_month is not None and first_unfixed_eng_bmps is not None:

                        first_unfixed_old_bmps = old_monthly_bmp_impl.get(first_unfixed_month, {})
                        for ws_idx in range(nws):
                            unified_upgrade_decisions[ws_idx] = {}
                            base_eng_bmps = first_unfixed_eng_bmps.get(ws_idx, [])
                            old_bmps = first_unfixed_old_bmps.get(ws_idx, [])
                            

                            old_bmps_by_type = {}
                            for old_b in old_bmps:
                                if not isinstance(old_b, str) or ('(' in old_b and 'start=' in old_b):
                                    continue
                                for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                    if old_b in opts:
                                        old_bmps_by_type[ann_bmp] = old_b
                                        break
                            

                            new_bmps_by_type = {}
                            for eng_bmp in base_eng_bmps:
                                if not isinstance(eng_bmp, str):
                                    continue
                                for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                    if eng_bmp in opts:
                                        new_bmps_by_type[ann_bmp] = eng_bmp
                                        break
                            

                            watershed_annual_bmps = monthly_obj.watershed_bmp_index_map.get(ws_idx, [])
                            

                            for ann_bmp in watershed_annual_bmps:
                                if ann_bmp not in monthly_obj.annual_to_monthly_bmps:
                                    continue
                                
                                monthly_opts = monthly_obj.annual_to_monthly_bmps[ann_bmp]
                                old_bmp = old_bmps_by_type.get(ann_bmp, None)
                                new_bmp = new_bmps_by_type.get(ann_bmp, None)
                                
                                if old_bmp is None or new_bmp is None:
                                    continue
                                
                                old_idx = monthly_opts.index(old_bmp)
                                new_idx = monthly_opts.index(new_bmp)
                                

                                max_level_idx = old_idx
                                for month in months:
                                    if month not in fixed_monthly_bmps:
                                        month_max_level = max_bmp_levels[month][ws_idx].get(ann_bmp, old_idx)
                                        max_level_idx = max(max_level_idx, month_max_level)
                                
                                max_idx = len(monthly_opts) - 1
                                

                                upgrade_probability = ENGINEERING_BMP_UPGRADE_PROBABILITY
                                rand_val = random.random()
                                
                                if new_idx < max_level_idx:

                                    if rand_val < upgrade_probability and max_level_idx < max_idx:
                                        higher_indices = list(range(max_level_idx + 1, max_idx + 1))
                                        if higher_indices:
                                            selected_higher_idx = random.choice(higher_indices)
                                            unified_upgrade_decisions[ws_idx][ann_bmp] = (True, selected_higher_idx, False)
                                        else:
                                            unified_upgrade_decisions[ws_idx][ann_bmp] = (False, max_level_idx, False)
                                    else:
                                        unified_upgrade_decisions[ws_idx][ann_bmp] = (False, max_level_idx, False)
                                elif new_idx == max_level_idx:

                                    if rand_val < upgrade_probability and max_level_idx < max_idx:
                                        higher_indices = list(range(max_level_idx + 1, max_idx + 1))
                                        if higher_indices:
                                            selected_higher_idx = random.choice(higher_indices)
                                            unified_upgrade_decisions[ws_idx][ann_bmp] = (True, selected_higher_idx, False)
                                        else:
                                            unified_upgrade_decisions[ws_idx][ann_bmp] = (False, max_level_idx, False)
                                    else:
                                        unified_upgrade_decisions[ws_idx][ann_bmp] = (False, max_level_idx, False)
                                else:

                                    if rand_val < upgrade_probability:
                                        unified_upgrade_decisions[ws_idx][ann_bmp] = (False, new_idx, True)
                                    else:
                                        unified_upgrade_decisions[ws_idx][ann_bmp] = (False, max_level_idx, False)
                    
                    for month in months:
                        if month in best_bmp_impl_by_month_new:

                            if month in fixed_monthly_bmps:
                                current_monthly_bmp_impl[month] = fixed_monthly_bmps[month]



                            else:

                                new_month_bmps_raw = best_bmp_impl_by_month_new[month]
                                


                                if isinstance(new_month_bmps_raw, dict):

                                    first_key = next(iter(new_month_bmps_raw.keys())) if new_month_bmps_raw else None
                                    if first_key is not None and isinstance(first_key, int) and 0 <= first_key < nws:

                                        new_month_bmps = new_month_bmps_raw
                                    else:


                                        if month in new_month_bmps_raw and isinstance(new_month_bmps_raw[month], dict):
                                            new_month_bmps = new_month_bmps_raw[month]
                                        else:
                                            print(f"Warning: best_bmp_impl_by_month_new[{month}] has incorrect format, skipping update")
                                            continue
                                else:
                                    print(f"Warning: best_bmp_impl_by_month_new[{month}] is not a dict, type: {type(new_month_bmps_raw)}, skipping update")
                                    continue
                                
                                old_month_bmps = old_monthly_bmp_impl.get(month, {})
                                

                                adjusted_month_bmps = {}
                                for watershed_idx in range(nws):
                                    adjusted_month_bmps[watershed_idx] = []
                                    


                                    if first_unfixed_eng_bmps is not None and month != first_unfixed_month:

                                        base_eng_bmps = first_unfixed_eng_bmps.get(watershed_idx, [])
                                    else:

                                        base_eng_bmps = new_month_bmps.get(watershed_idx, [])
                                    


                                    month_indices = get_month_day_indices(period_name)
                                    month_day_indices = month_indices.get(month, [])
                                    
                                    raw_mgmt_bmps = []
                                    for b in new_month_bmps.get(watershed_idx, []):
                                        if isinstance(b, str) and '(' in b and 'start=' in b:

                                            try:
                                                start_day_str = b.split('start=')[1].split(')')[0]
                                                start_day = int(start_day_str)

                                                if start_day in month_day_indices:
                                                    raw_mgmt_bmps.append(b)
                                            except (ValueError, IndexError):

                                                continue
                                    

                                    current_mgmt_bmps = list(dict.fromkeys(raw_mgmt_bmps))
                                    
                                    old_bmps = old_month_bmps.get(watershed_idx, [])
                                    



                                    old_bmps_by_type = {}
                                    for old_b in old_bmps:
                                        if not isinstance(old_b, str):
                                            continue
                                        if '(' in old_b and 'start=' in old_b:
                                            continue

                                        for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                            if old_b in opts:
                                                old_bmps_by_type[ann_bmp] = old_b
                                                break
                                    

                                    new_bmps_by_type = {}
                                    for eng_bmp in base_eng_bmps:
                                        if not isinstance(eng_bmp, str):
                                            continue

                                        for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                            if eng_bmp in opts:
                                                new_bmps_by_type[ann_bmp] = eng_bmp
                                                break
                                        

                                    watershed_annual_bmps = monthly_obj.watershed_bmp_index_map.get(watershed_idx, [])
                                    

                                    for ann_bmp in watershed_annual_bmps:
                                        if ann_bmp not in monthly_obj.annual_to_monthly_bmps:
                                            continue
                                        
                                        monthly_opts = monthly_obj.annual_to_monthly_bmps[ann_bmp]
                                        old_bmp = old_bmps_by_type.get(ann_bmp, None)
                                        new_bmp = new_bmps_by_type.get(ann_bmp, None)
                                        
                                        if old_bmp is None:

                                            if new_bmp is not None:
                                                adjusted_month_bmps[watershed_idx].append(new_bmp)
                                            continue
                                        
                                        if new_bmp is None:

                                            adjusted_month_bmps[watershed_idx].append(old_bmp)
                                            continue
                                        

                                        old_idx = monthly_opts.index(old_bmp)
                                        new_idx = monthly_opts.index(new_bmp)
                                        

                                        max_level_idx = max_bmp_levels[month][watershed_idx].get(ann_bmp, old_idx)
                                        

                                        max_idx = len(monthly_opts) - 1
                                        if max_level_idx >= max_idx:

                                            max_level_bmp = monthly_opts[max_level_idx]
                                            adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                            continue
                                        


                                        if month not in fixed_monthly_bmps and unified_upgrade_decisions.get(watershed_idx, {}).get(ann_bmp) is not None:

                                            should_upgrade, target_idx, use_new_bmp = unified_upgrade_decisions[watershed_idx][ann_bmp]
                                            if should_upgrade:

                                                upgraded_bmp = monthly_opts[target_idx]
                                                adjusted_month_bmps[watershed_idx].append(upgraded_bmp)

                                                max_bmp_levels[month][watershed_idx][ann_bmp] = target_idx
                                            elif use_new_bmp:

                                                adjusted_month_bmps[watershed_idx].append(new_bmp)

                                                max_bmp_levels[month][watershed_idx][ann_bmp] = new_idx
                                            else:

                                                max_level_bmp = monthly_opts[target_idx]
                                                adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                        else:

                                            if new_idx < max_level_idx:


                                                upgrade_probability = ENGINEERING_BMP_UPGRADE_PROBABILITY
                                                if random.random() < upgrade_probability and max_level_idx < max_idx:

                                                    higher_indices = list(range(max_level_idx + 1, max_idx + 1))
                                                    if higher_indices:
                                                        selected_higher_idx = random.choice(higher_indices)
                                                        upgraded_bmp = monthly_opts[selected_higher_idx]
                                                        adjusted_month_bmps[watershed_idx].append(upgraded_bmp)

                                                        max_bmp_levels[month][watershed_idx][ann_bmp] = selected_higher_idx
                                                    else:

                                                        max_level_bmp = monthly_opts[max_level_idx]
                                                        adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                                else:

                                                    max_level_bmp = monthly_opts[max_level_idx]
                                                    adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                            elif new_idx == max_level_idx:

                                                upgrade_probability = ENGINEERING_BMP_UPGRADE_PROBABILITY
                                                if random.random() < upgrade_probability and max_level_idx < max_idx:

                                                    higher_indices = list(range(max_level_idx + 1, max_idx + 1))
                                                    if higher_indices:
                                                        selected_higher_idx = random.choice(higher_indices)
                                                        upgraded_bmp = monthly_opts[selected_higher_idx]
                                                        adjusted_month_bmps[watershed_idx].append(upgraded_bmp)

                                                        max_bmp_levels[month][watershed_idx][ann_bmp] = selected_higher_idx
                                                    else:

                                                        max_level_bmp = monthly_opts[max_level_idx]
                                                        adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                                else:

                                                    max_level_bmp = monthly_opts[max_level_idx]
                                                    adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                            else:


                                                upgrade_probability = ENGINEERING_BMP_UPGRADE_PROBABILITY
                                                if random.random() < upgrade_probability:

                                                    adjusted_month_bmps[watershed_idx].append(new_bmp)

                                                    max_bmp_levels[month][watershed_idx][ann_bmp] = new_idx
                                                else:

                                                    max_level_bmp = monthly_opts[max_level_idx]
                                                    adjusted_month_bmps[watershed_idx].append(max_level_bmp)
                                    


                                    seen_bmp_strings = set()
                                    for mgmt_bmp in current_mgmt_bmps:
                                        if isinstance(mgmt_bmp, str) and '(' in mgmt_bmp and 'start=' in mgmt_bmp:

                                            if mgmt_bmp not in seen_bmp_strings:
                                                adjusted_month_bmps[watershed_idx].append(mgmt_bmp)
                                                seen_bmp_strings.add(mgmt_bmp)
                                
                                current_monthly_bmp_impl[month] = adjusted_month_bmps

                                month_indices = get_month_day_indices(period_name)
                                month_day_indices = month_indices.get(month, [])
                                
                                filtered_adjusted_bmps = {}
                                for ws, bmps in adjusted_month_bmps.items():
                                    if not isinstance(bmps, list):
                                        filtered_adjusted_bmps[ws] = []
                                        continue
                                    
                                    filtered_bmps = []
                                    for bmp in bmps:
                                        if not isinstance(bmp, str):
                                            continue

                                        if '(' not in bmp or 'start=' not in bmp:
                                            filtered_bmps.append(bmp)
                                        else:

                                            try:
                                                start_day_str = bmp.split('start=')[1].split(')')[0]
                                                start_day = int(start_day_str)
                                                if start_day in month_day_indices:
                                                    filtered_bmps.append(bmp)
                                            except (ValueError, IndexError):

                                                continue
                                    
                                    filtered_adjusted_bmps[ws] = filtered_bmps
                                
                                monthly_bmp_configs[month] = filtered_adjusted_bmps
                        elif month in fixed_monthly_bmps:
                            current_monthly_bmp_impl[month] = fixed_monthly_bmps[month]


                            month_indices = get_month_day_indices(period_name)
                            month_day_indices = month_indices.get(month, [])
                            
                            filtered_fixed_bmps = {}
                            for ws, bmps in fixed_monthly_bmps[month].items():
                                if not isinstance(bmps, list):
                                    filtered_fixed_bmps[ws] = []
                                    continue
                                
                                filtered_bmps = []
                                for bmp in bmps:
                                    if not isinstance(bmp, str):
                                        continue

                                    if '(' not in bmp or 'start=' not in bmp:
                                        filtered_bmps.append(bmp)
                                    else:

                                        try:
                                            start_day_str = bmp.split('start=')[1].split(')')[0]
                                            start_day = int(start_day_str)
                                            if start_day in month_day_indices:
                                                filtered_bmps.append(bmp)
                                        except (ValueError, IndexError):

                                            continue
                                
                                filtered_fixed_bmps[ws] = filtered_bmps
                            

                            monthly_bmp_configs[month] = filtered_fixed_bmps
                    

                    for month in months:
                        if month not in fixed_monthly_bmps:

                            for ws_idx in range(nws):
                                bmps = current_monthly_bmp_impl[month].get(ws_idx, [])
                                if not isinstance(bmps, list):
                                    continue
                                for bmp in bmps:
                                    if not isinstance(bmp, str) or ('(' in bmp and 'start=' in bmp):
                                        continue

                                    for ann_bmp, opts in monthly_obj.annual_to_monthly_bmps.items():
                                        if bmp in opts:
                                            bmp_idx = opts.index(bmp)

                                            if ann_bmp not in max_bmp_levels[month][ws_idx]:
                                                max_bmp_levels[month][ws_idx][ann_bmp] = bmp_idx
                                            else:
                                                max_bmp_levels[month][ws_idx][ann_bmp] = max(
                                                    max_bmp_levels[month][ws_idx][ann_bmp], bmp_idx
                                                )
                                            break
                    




                    
                    for future_month_idx in range(month_idx + 1, len(months)):
                        future_month = months[future_month_idx]



                        old_month_bmps = old_monthly_bmp_impl.get(future_month, {})
                        new_month_bmps = current_monthly_bmp_impl.get(future_month, {})
                        

                        month_incremental_cost = 0
                        for watershed_idx in range(nws):
                            old_bmps = old_month_bmps.get(watershed_idx, [])
                            new_bmps = new_month_bmps.get(watershed_idx, [])
                            

                            if not isinstance(old_bmps, list):
                                old_bmps = []
                            if not isinstance(new_bmps, list):
                                new_bmps = []
                            

                            old_eng_bmps = [b for b in old_bmps if isinstance(b, str) and ('(' not in b or 'start=' not in b)]
                            new_eng_bmps = [b for b in new_bmps if isinstance(b, str) and ('(' not in b or 'start=' not in b)]
                            old_mgmt_bmps = [b for b in old_bmps if isinstance(b, str) and '(' in b and 'start=' in b]
                            new_mgmt_bmps = [b for b in new_bmps if isinstance(b, str) and '(' in b and 'start=' in b]
                            



                            if watershed_idx in monthly_obj.watershed_bmp_index_map:
                                annual_bmps = monthly_obj.watershed_bmp_index_map[watershed_idx]
                                

                                for annual_bmp in annual_bmps:
                                    if annual_bmp not in monthly_obj.annual_to_monthly_bmps:
                                        continue
                                    
                                    monthly_opts = monthly_obj.annual_to_monthly_bmps[annual_bmp]
                                    if len(monthly_opts) == 0:
                                        continue
                                    

                                    old_bmp = None
                                    for old_b in old_eng_bmps:
                                        if not isinstance(old_b, str):
                                            continue
                                        if '(' in old_b and 'start=' in old_b:
                                            continue
                                        if old_b in monthly_opts:
                                            old_bmp = old_b
                                            break
                                    

                                    new_bmp = None
                                    for new_b in new_eng_bmps:
                                        if not isinstance(new_b, str):
                                            continue
                                        if '(' in new_b and 'start=' in new_b:
                                            continue
                                        if new_b in monthly_opts:
                                            new_bmp = new_b
                                            break
                                    

                                    if new_bmp is not None:
                                        if old_bmp is None:



                                            old_bmp = monthly_opts[0]
                                        

                                        if old_bmp != new_bmp:
                                            old_idx = monthly_opts.index(old_bmp)
                                            new_idx = monthly_opts.index(new_bmp)
                                            if new_idx > old_idx:
                                                incremental_cost = calculate_incremental_cost(
                                                    old_bmp, new_bmp, monthly_obj.BMP_COSTS
                                                )
                                                month_incremental_cost += incremental_cost
                            




                            old_mgmt_set = set(old_mgmt_bmps)
                            new_mgmt_set = set(new_mgmt_bmps)
                            

                            added_mgmt_bmps = new_mgmt_set - old_mgmt_set
                            for mgmt_bmp_str in added_mgmt_bmps:

                                if '(' in mgmt_bmp_str and 'start=' in mgmt_bmp_str:
                                    mgmt_bmp_name = mgmt_bmp_str.split('(')[0]
                                    if mgmt_bmp_name in monthly_obj.MANAGEMENT_COSTS:

                                        mgmt_cost = monthly_obj.MANAGEMENT_COSTS[mgmt_bmp_name][watershed_idx]
                                        month_incremental_cost += mgmt_cost
                        

                        monthly_incremental_costs[future_month] = month_incremental_cost
                    

                    adjusted_monthly_costs = calculate_monthly_costs_from_bmps(
                        current_monthly_bmp_impl, months, monthly_obj
                    )
                    optimization_monthly_costs[adjustment_count] = adjusted_monthly_costs.copy()
                    

                    adjusted_total_contribution = calculate_contribution_from_bmps(
                        current_monthly_bmp_impl, period_name, monthly_obj, fixed_monthly_bmps
                    )
                    


                    optimization_bmp_configs[adjustment_count] = {}
                    for opt_month in months:
                        if opt_month in best_bmp_impl_by_month_new:
                            optimization_bmp_configs[adjustment_count][opt_month] = best_bmp_impl_by_month_new[opt_month].copy()
                        elif opt_month in fixed_monthly_bmps:
                            optimization_bmp_configs[adjustment_count][opt_month] = fixed_monthly_bmps[opt_month].copy()
                        else:
                            optimization_bmp_configs[adjustment_count][opt_month] = {}
                    


                    adjusted_total_cost = sum(adjusted_monthly_costs.values())
                    optimization_results[adjustment_count] = {
                        'cost': adjusted_total_cost,
                        'contribution': adjusted_total_contribution,
                        'triggered_month': triggered_month_for_this_adjustment
                    }
                    
                    print(f"  Re-optimization completed: Cost = {adjusted_total_cost:.2f}, Contribution = {adjusted_total_contribution:.2f} (Adjusted)")
                    print(f"  Original algorithm results: Cost = {best_cost_new:.2f}, Contribution = {best_contribution_new:.2f}")
                else:
                    print(f"  Re-optimization did not find a feasible solution")
            else:
                if exceedance_prob <= 0.2:
                    print(f"  Exceedance probability <= 20%, no adjustment needed")
                else:
                    print(f"  Already the last month, no adjustment needed")
                


                if month in current_monthly_bmp_impl:

                    month_indices = get_month_day_indices(period_name)
                    month_day_indices = month_indices.get(month, [])
                    
                    filtered_month_bmps = {}
                    for ws, bmps in current_monthly_bmp_impl[month].items():
                        if not isinstance(bmps, list):
                            filtered_month_bmps[ws] = []
                            continue
                        
                        filtered_bmps = []
                        for bmp in bmps:
                            if not isinstance(bmp, str):
                                continue

                            if '(' not in bmp or 'start=' not in bmp:
                                filtered_bmps.append(bmp)
                            else:

                                try:
                                    start_day_str = bmp.split('start=')[1].split(')')[0]
                                    start_day = int(start_day_str)
                                    if start_day in month_day_indices:
                                        filtered_bmps.append(bmp)
                                except (ValueError, IndexError):

                                    continue
                        
                        filtered_month_bmps[ws] = filtered_bmps
                    

                    monthly_bmp_configs[month] = filtered_month_bmps
        
        print(f"\n{period_name} hydrological period daily-scale optimization completed!")
        

        monthly_feedback_results[period_name] = {
            'adjustment_count': adjustment_count,
            'fixed_monthly_bmps': fixed_monthly_bmps,
            'monthly_incremental_costs': monthly_incremental_costs,
            'final_monthly_bmps': current_monthly_bmp_impl.copy(),
            'monthly_bmp_configs': monthly_bmp_configs,
            'adjustment_triggered_months': adjustment_triggered_months,
            'optimization_monthly_costs': optimization_monthly_costs,
            'optimization_bmp_configs': optimization_bmp_configs,
            'optimization_results': optimization_results
        }
    

    print_monthly_results(period_results)
    print_monthly_feedback_results(monthly_feedback_results, daily_results)
    print_daily_results(daily_results)
    

    save_results_to_excel(period_results, daily_results, monthly_feedback_results, monthly_obj)
    

    print(f"\n{'='*70}")
    print("Total cost statistics")
    print(f"{'='*70}\n")
    
    total_monthly_cost = 0
    total_daily_cost = 0
    
    for period_name in HYDROLOGICAL_PERIODS.keys():
        monthly_cost = period_results[period_name]['best_cost']
        total_monthly_cost += monthly_cost
        
        period_daily_cost = 0
        if period_name in daily_results:
            for day in daily_results[period_name]:
                if daily_results[period_name][day] is not None and daily_results[period_name][day]['cost'] is not None:
                    period_daily_cost += daily_results[period_name][day]['cost']
            total_daily_cost += period_daily_cost
        
        print(f"{period_name} hydrological period:")
        print(f"  Monthly-scale cost:  {monthly_cost:.2f}")
        print(f"  Daily-scale cost:  {period_daily_cost:.2f}")
        print(f"  Total cost:  {monthly_cost + period_daily_cost:.2f}")
        print()
    
    print(f"Total for all hydrological periods:")
    print(f"  Total monthly-scale cost:  {total_monthly_cost:.2f}")
    print(f"  Total daily-scale cost:  {total_daily_cost:.2f}")
    print(f"  Total cost:  {total_monthly_cost + total_daily_cost:.2f}")
    print(f"{'='*70}\n")

