import traceback


def cameltosnake(camel_string: str) -> str:
    if not camel_string:
        return ""
    elif camel_string[0].isupper():
        return f"_{camel_string[0].lower()}{cameltosnake(camel_string[1:])}"
    else:
        return f"{camel_string[0]}{cameltosnake(camel_string[1:])}"


def camel_to_snake(s):
    if len(s) <= 1:
        return s.lower()

    return cameltosnake(s[0].lower() + s[1:])


def is_notebook():
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return True
    except Exception:
        return False


def record_exception(span, exception):
    """Record an exception without the ones that it contains or that caused it, which can quote request headers."""
    if span.is_recording():
        stacktrace = ["Traceback (most recent call last):\n", *traceback.format_tb(exception.__traceback__)]
        stacktrace += traceback.format_exception_only(type(exception), exception)
        span.record_exception(exception, attributes={"exception.stacktrace": "".join(stacktrace)})
