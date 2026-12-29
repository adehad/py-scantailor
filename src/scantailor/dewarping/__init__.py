"""Dewarping module for correcting page curvature.

This module provides tools for correcting perspective distortion from
curved page surfaces (like book spines) using a cylindrical surface model.

The dewarping process involves:
1. Defining the page edges as curves (top and bottom)
2. Creating a distortion model from these curves
3. Using the cylindrical surface dewarper to map between
   warped (curved) and dewarped (flat) coordinates
"""

DEFAULT_MIN_SPAN_PERCENT = 40
"""Least distance between the top and bottom curves for a model to be used.

It is a share of the content height, in percent. Automatic dewarping refuses a model
whose curves lie closer together. Measured on a book of 197 pages.
"""
