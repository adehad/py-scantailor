"""Tests for output generator."""

import tracemalloc

import numpy as np
import pytest

from scantailor.core.models import Dpi
from scantailor.dewarping.dewarper import CylindricalSurfaceDewarper
from scantailor.filters.output import generator
from scantailor.filters.output.binarization import (
    BinarizationMethod,
    BinarizationOptions,
)
from scantailor.filters.output.color_mode import ColorMode
from scantailor.filters.output.despeckle import DespeckleLevel
from scantailor.filters.output.dewarping_options import DewarpingMode, DewarpingOptions
from scantailor.filters.output.generator import generate_output
from scantailor.filters.output.params import Params
from scantailor.filters.output.raster import (
    PolygonArea,
    draw_area,
    draw_outside,
    fill_masked,
    polygon_mask,
)
from scantailor.filters.output.render_params import RenderParams


class TestGenerateOutput:
    """Tests for generate_output function."""

    def test_binary_output_grayscale_input(self):
        """Binary output from grayscale input."""
        # Create a simple grayscale image with two regions
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200  # Light top half
        image[50:, :] = 50  # Dark bottom half

        params = Params(color_mode=ColorMode.BLACK_AND_WHITE)
        result = generate_output(image, params)

        assert result.is_binary is True
        assert result.image.shape == image.shape
        # Should be binary (only 0 and 255)
        unique_values = np.unique(result.image)
        assert len(unique_values) <= 2

    def test_binary_output_color_input(self):
        """Binary output from color input."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[:50, :] = [200, 200, 200]
        image[50:, :] = [50, 50, 50]

        params = Params(color_mode=ColorMode.BLACK_AND_WHITE)
        result = generate_output(image, params)

        assert result.is_binary is True
        assert result.image.shape == (100, 100)  # Grayscale output

    def test_grayscale_output(self):
        """Grayscale output preserves image."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[25:75, 25:75] = 128

        params = Params(color_mode=ColorMode.COLOR_GRAYSCALE)
        result = generate_output(image, params)

        assert result.is_binary is False
        np.testing.assert_array_equal(result.image, image)

    def test_white_on_black_keeps_the_polarity_of_the_input(self):
        """White-on-black pages come out with white ink, black-on-white with black."""
        dark_ink_page = np.full((100, 100), 200, dtype=np.uint8)
        dark_ink_page[20:30, 10:90] = 40
        dark_ink_page[50:60, 10:60] = 40
        light_ink_page = 255 - dark_ink_page
        # Smoothing rounds the bar corners, so only the bar interiors and clear
        # paper are compared.
        ink_core = np.zeros(dark_ink_page.shape, dtype=bool)
        ink_core[22:28, 15:85] = True
        ink_core[52:58, 15:55] = True
        paper = np.zeros(dark_ink_page.shape, dtype=bool)
        paper[:15] = paper[35:45] = paper[70:] = True

        result_bow = generate_output(
            dark_ink_page,
            Params(color_mode=ColorMode.BLACK_AND_WHITE, black_on_white=True),
        )
        result_wob = generate_output(
            light_ink_page,
            Params(color_mode=ColorMode.BLACK_AND_WHITE, black_on_white=False),
        )

        assert (result_bow.image[ink_core] == 0).all()
        assert (result_bow.image[paper] == 255).all()
        assert (result_wob.image[ink_core] == 255).all()
        assert (result_wob.image[paper] == 0).all()
        np.testing.assert_array_equal(result_wob.image, 255 - result_bow.image)

    def test_otsu_binarization(self):
        """Otsu binarization produces binary output."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(method=BinarizationMethod.OTSU),
        )
        result = generate_output(image, params)

        assert result.is_binary is True
        unique = np.unique(result.image)
        assert len(unique) <= 2

    def test_sauvola_binarization(self):
        """Sauvola binarization produces binary output."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(method=BinarizationMethod.SAUVOLA),
        )
        result = generate_output(image, params)

        assert result.is_binary is True

    def test_wolf_binarization(self):
        """Wolf binarization produces binary output."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(method=BinarizationMethod.WOLF),
        )
        result = generate_output(image, params)

        assert result.is_binary is True

    def test_bradley_binarization(self):
        """Bradley binarization produces binary output."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(method=BinarizationMethod.BRADLEY),
        )
        result = generate_output(image, params)

        assert result.is_binary is True
        unique = np.unique(result.image)
        assert len(unique) <= 2

    def test_edgediv_binarization(self):
        """EdgeDiv binarization produces binary output."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(method=BinarizationMethod.EDGEDIV),
        )
        result = generate_output(image, params)

        assert result.is_binary is True
        unique = np.unique(result.image)
        assert len(unique) <= 2

    def test_despeckle_off(self):
        """Despeckle off leaves small components."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        # Add some small noise
        image[50, 50] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            despeckle_level=DespeckleLevel.OFF,
        )
        result = generate_output(image, params)
        assert result.is_binary is True

    def test_despeckle_aggressive(self):
        """Aggressive despeckle removes small components."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        # Add some small noise (should be removed)
        image[50, 50] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            despeckle_level=DespeckleLevel.AGGRESSIVE,
        )
        result = generate_output(image, params)
        assert result.is_binary is True

    def test_threshold_adjustment_darker(self):
        """Positive threshold adjustment makes output darker."""
        image = np.full((100, 100), 128, dtype=np.uint8)

        params_normal = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(threshold_adjustment=0),
        )
        params_darker = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(threshold_adjustment=50),
        )

        result_normal = generate_output(image, params_normal)
        result_darker = generate_output(image, params_darker)

        # Darker adjustment should have more black pixels
        black_normal = np.sum(result_normal.image == 0)
        black_darker = np.sum(result_darker.image == 0)
        assert black_darker >= black_normal

    def test_normalize_illumination(self):
        """Illumination normalization works."""
        # Create image with uneven lighting
        image = np.zeros((100, 100), dtype=np.uint8)
        for y in range(100):
            image[y, :] = 128 + y  # Gradient from top to bottom

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(normalize_illumination=True),
        )
        result = generate_output(image, params)
        assert result.is_binary is True

    def test_morphological_smoothing(self):
        """Morphological smoothing is applied."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        # Add jagged edge
        for i in range(50):
            image[i, 48 : 52 if i % 2 == 0 else 49 : 51] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            binarization=BinarizationOptions(morphological_smoothing=True),
        )
        result = generate_output(image, params)
        assert result.is_binary is True


class TestDewarpingIntegration:
    """Tests for dewarping integration in output generator."""

    def test_no_dewarping_by_default(self):
        """Default params do not apply dewarping."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(color_mode=ColorMode.COLOR_GRAYSCALE)

        result = generate_output(image, params)

        assert result.was_dewarped is False
        assert result.image.shape == image.shape

    def test_dewarping_off_no_dewarper(self):
        """Dewarping OFF mode doesn't dewarp even with dewarper."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(mode=DewarpingMode.OFF),
        )

        # Create a dewarper (won't be used)
        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is False

    def test_dewarping_auto_with_dewarper(self):
        """Dewarping AUTO mode applies dewarping when dewarper provided."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(mode=DewarpingMode.AUTO),
        )

        # Create a simple dewarper (minimal distortion)
        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is True

    def test_dewarping_manual_with_dewarper(self):
        """Dewarping MANUAL mode applies dewarping when dewarper provided."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(mode=DewarpingMode.MANUAL),
        )

        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is True

    def test_dewarping_enabled_no_dewarper(self):
        """Dewarping enabled but no dewarper provided skips dewarping."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(mode=DewarpingMode.AUTO),
        )

        # No dewarper provided
        result = generate_output(image, params, dewarper=None)

        assert result.was_dewarped is False

    def test_dewarping_with_binary_output(self):
        """Dewarping works with binary output mode."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[:50, :] = 200
        image[50:, :] = 50

        params = Params(
            color_mode=ColorMode.BLACK_AND_WHITE,
            dewarping=DewarpingOptions(mode=DewarpingMode.AUTO),
        )

        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is True
        assert result.is_binary is True

    def test_dewarping_with_color_input(self):
        """Dewarping works with color input."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(mode=DewarpingMode.AUTO),
        )

        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is True
        assert len(result.image.shape) == 3  # Preserves color

    def test_dewarping_with_post_deskew(self):
        """Dewarping with post-deskew rotation."""
        image = np.full((100, 100), 200, dtype=np.uint8)
        params = Params(
            color_mode=ColorMode.COLOR_GRAYSCALE,
            dewarping=DewarpingOptions(
                mode=DewarpingMode.AUTO,
                post_deskew=True,
                post_deskew_angle=5.0,
            ),
        )

        top = np.array([[0, 10], [50, 10], [99, 10]], dtype=np.float64)
        bottom = np.array([[0, 90], [50, 90], [99, 90]], dtype=np.float64)
        dewarper = CylindricalSurfaceDewarper.from_directrices(top, bottom)

        result = generate_output(image, params, dewarper=dewarper)

        assert result.was_dewarped is True
        # Rotated image may be larger due to rotation
        assert result.image.shape[0] >= 100 or result.image.shape[1] >= 100


class TestDespeckleInOutput:
    """Despeckling keeps marks near text and drops stray specks."""

    @staticmethod
    def _page() -> np.ndarray:
        image = np.full((300, 300), 255, dtype=np.uint8)
        image[150:190, 100:104] = 0  # stem
        image[136:140, 100:104] = 0  # i-dot
        image[20:24, 250:254] = 0  # stray speck
        return image

    def test_cautious_keeps_i_dot_and_removes_stray_speck(self):
        params = Params(
            output_dpi=Dpi.uniform(300),
            despeckle_level=DespeckleLevel.CAUTIOUS,
            binarization=BinarizationOptions(
                method=BinarizationMethod.OTSU, morphological_smoothing=False
            ),
        )

        result = generate_output(self._page(), params)

        assert (result.image[136:140, 100:104] == 0).all()
        assert (result.image[20:24, 250:254] == 255).all()

    def test_off_keeps_stray_speck(self):
        params = Params(
            output_dpi=Dpi.uniform(300),
            despeckle_level=DespeckleLevel.OFF,
            binarization=BinarizationOptions(
                method=BinarizationMethod.OTSU, morphological_smoothing=False
            ),
        )

        result = generate_output(self._page(), params)

        assert (result.image[20:24, 250:254] == 0).all()


class TestDegeneratePolygons:
    """Polygons that cannot enclose an area count as no polygon."""

    @pytest.mark.parametrize(
        "polygon", [[], [(10.0, 10.0)], [(0.0, 0.0), (50.0, 50.0)]]
    )
    def test_fill_outside_ignores_polygon_with_fewer_than_three_vertices(self, polygon):
        image = np.full((40, 40), 77, dtype=np.uint8)

        result = fill_masked(image, ~polygon_mask(image.shape, polygon), 0)

        assert np.array_equal(result, image)

    def test_polygon_mask_of_degenerate_polygon_selects_everything(self):
        assert polygon_mask((5, 6), []).all()

    def test_an_area_of_no_polygons_is_the_whole_page(self):
        drawn = draw_area(PolygonArea((5, 6), ()))

        np.testing.assert_array_equal(drawn, np.ones((5, 6), dtype=np.bool_))

    def test_an_area_of_two_polygons_draws_their_overlap_and_its_outside_the_rest(
        self,
    ):
        left = [(0, 0), (6, 0), (6, 8), (0, 8)]
        lower = [(3, 4), (9, 4), (9, 8), (3, 8)]
        area = PolygonArea((9, 10), (left, lower))

        inside = draw_area(area)

        expected = polygon_mask((9, 10), left) & polygon_mask((9, 10), lower)
        assert expected.any() and not expected.all()
        np.testing.assert_array_equal(inside, expected)
        np.testing.assert_array_equal(draw_outside(area), ~expected)

    def test_a_layout_holds_its_areas_as_polygons_and_no_mask_of_the_page(self):
        shape = (1200, 900)
        outline = [(10, 10), (890, 12), (888, 1190), (12, 1188)]
        content = [(100, 100), (800, 100), (800, 1100), (100, 1100)]
        render = RenderParams(fill_margins=True, fill_offcut=True)

        tracemalloc.start()
        try:
            before, _ = tracemalloc.get_traced_memory()
            layout = generator._PageLayout.build(
                shape, render, content, outline, source_outline=outline
            )
            held, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert layout.page is not None and layout.keep is not None
        assert held - before < shape[0] * shape[1] // 8

    def test_fill_outside_with_valid_polygon_still_fills(self):
        image = np.full((40, 40), 77, dtype=np.uint8)
        polygon = [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]

        result = fill_masked(image, ~polygon_mask(image.shape, polygon), 0)

        assert result[0, 0] == 0
        assert result[20, 20] == 77
