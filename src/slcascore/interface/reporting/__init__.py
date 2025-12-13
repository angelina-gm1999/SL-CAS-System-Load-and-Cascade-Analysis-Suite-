from .renderer import TemplateRenderer
def html_to_pdf(*args, **kwargs):
    from .pdf import html_to_pdf as _html_to_pdf
    return _html_to_pdf(*args, **kwargs)
from .summary import build_exec_summary
from .plots import embed_plot_json

