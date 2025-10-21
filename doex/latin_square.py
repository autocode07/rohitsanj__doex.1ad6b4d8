import numpy as np

from .utils import (
    p_value,
    create_anova_table,
    multiple_comparisons,
)


class LatinSquare:
    def __init__(self, treatments_order, treatments_values, alpha=0.05):
        self.alpha = alpha
        self.treatments = list()
        self.treatments_order = np.array(treatments_order)
        self.treatments_values = np.array(treatments_values)

        if self.treatments_order.shape != self.treatments_values.shape:
            raise ValueError("treatments_order and treatments_values must have same shape")

        self._validate_treatments_order()

        # Check for missing values and handle if present
        num_missing = np.count_nonzero(np.isnan(self.treatments_values))
        if num_missing == 1:
            loc = np.argwhere(np.isnan(self.treatments_values))[0]
            self._handle_1_missing(loc)
            print(
                "Treatment values after handling 1 missing value at ({}, {}):".format(
                    loc[0], loc[1]
                )
            )
            print(self.treatments_values)
        elif num_missing > 1:
            raise NotImplementedError("Can only handle 1 missing value")

        self.combined_data = np.dstack((self.treatments_order, self.treatments_values))
        n_rows, n_cols = self.treatments_values.shape
        self.treatments_data = self._create_treatments_data(self.combined_data)

        N = 0
        for entry in self.treatments_values:
            N += len(entry)

        self.correction_factor = np.square(np.sum(self.treatments_values)) / N

        # Calculate Sum of Squares
        self.row_totals = np.sum(self.treatments_values, axis=1)
        self.ss_rows = np.sum(np.square(self.row_totals)) / n_cols
        self.ss_rows = self.ss_rows - self.correction_factor

        self.column_totals = np.sum(self.treatments_values, axis=0)
        self.ss_columns = np.sum(np.square(self.column_totals)) / n_rows
        self.ss_columns = self.ss_columns - self.correction_factor

        self.treatment_totals = np.sum(self.treatments_data, axis=1)
        self.ss_treatments = np.sum(np.square(self.treatment_totals)) / len(self.treatments)
        self.ss_treatments = self.ss_treatments - self.correction_factor

        self.ss_total = np.sum(np.square(self.treatments_values)) - self.correction_factor

        self.ss_error = self.ss_total - (self.ss_rows + self.ss_columns + self.ss_treatments)

        # Calculate Degrees of Freedom
        self.dof_rows = n_rows - 1
        self.dof_columns = n_cols - 1
        self.dof_treatments = len(self.treatments) - 1
        self.dof_total = N - 1
        self.dof_error = self.dof_total - (
            self.dof_rows + self.dof_columns + self.dof_treatments + num_missing
        )

        # Calculate Mean Sum of Squares
        self.mss_rows = self.ss_rows / self.dof_rows
        self.mss_columns = self.ss_columns / self.dof_columns
        self.mss_treatments = self.ss_treatments / self.dof_treatments
        self.mss_error = self.ss_error / self.dof_error

        self.f_rows = self.mss_rows / self.mss_error
        self.f_columns = self.mss_columns / self.mss_error
        self.f_treatments = self.mss_treatments / self.mss_error

        self.p_rows = p_value(self.f_rows, self.dof_rows, self.dof_error)
        self.p_columns = p_value(self.f_columns, self.dof_columns, self.dof_error)
        self.p_treatments = p_value(self.f_treatments, self.dof_treatments, self.dof_error)

        # Display results
        self.table = self._create_table()
        print(self.table)

    def multiple_comparisons(self):
        # Display multiple comparisons result
        print(
            multiple_comparisons(
                self.treatments, self.treatments_data, self.dof_error, np.sqrt(self.mss_error)
            )
        )

    def _validate_treatments_order(self):
        """TODO: Implement this function"""
        # Check if the array is square
        n_rows, n_cols = self.treatments_order.shape
        if n_rows != n_cols:
            raise ValueError("treatments_order must be a square array")
    
        n = n_rows
    
        # Get unique treatments
        unique_treatments = np.unique(self.treatments_order)
    
        # Check if number of unique treatments equals the dimension
        if len(unique_treatments) != n:
            raise ValueError(f"Number of unique treatments ({len(unique_treatments)}) must equal the dimension ({n})")
    
        # Check each row has all treatments exactly once
        for i in range(n):
            row_treatments = np.unique(self.treatments_order[i, :])
            if len(row_treatments) != n or not np.array_equal(np.sort(row_treatments), np.sort(unique_treatments)):
                raise ValueError(f"Row {i} does not contain each treatment exactly once")
    
        # Check each column has all treatments exactly once
        for j in range(n):
            col_treatments = np.unique(self.treatments_order[:, j])
            if len(col_treatments) != n or not np.array_equal(np.sort(col_treatments), np.sort(unique_treatments)):
                raise ValueError(f"Column {j} does not contain each treatment exactly once")
    
        # Populate the treatments list
        self.treatments = list(unique_treatments)

    def _create_treatments_data(self, combined_data):
        treatments_data = []
        for treatment in self.treatments:
            temp = []
            for row in combined_data:
                for data in row:
                    if treatment == data[0]:
                        temp.append(float(data[1]))
            treatments_data.append(temp)

        return treatments_data

    def _handle_1_missing(self, location):
        i, j = location
        v = self.treatments_values.shape[0]

        combined_data = np.dstack((self.treatments_order, self.treatments_values))
        treatments_data = self._create_treatments_data(combined_data)

        treatment = self.treatments_order[i, j]
        R = np.nansum(self.treatments_values[i, :])
        C = np.nansum(self.treatments_values[:, j])

        T = None
        for t, data in zip(self.treatments, treatments_data):
            if treatment == t:
                T = np.nansum(data)
                break

        S = np.nansum(self.treatments_values)

        self.treatments_values[i, j] = (v * (R + C + T) - 2 * S) / ((v - 1) * (v - 2))

    def _create_table(self):
        table = create_anova_table()

        rows = [
            [
                "Treatments",
                self.dof_treatments,
                self.ss_treatments,
                self.mss_treatments,
                self.f_treatments,
                self.p_treatments,
            ],
            [
                "Rows",
                self.dof_rows,
                self.ss_rows,
                self.mss_rows,
                self.f_rows,
                self.p_rows,
            ],
            [
                "Columns",
                self.dof_columns,
                self.ss_columns,
                self.mss_columns,
                self.f_columns,
                self.p_columns,
            ],
            ["Error", self.dof_error, self.ss_error, self.mss_error, "", ""],
            ["Total", self.dof_total, self.ss_total, "", "", ""],
        ]

        for row in rows:
            table.add_row(row)

        return table
