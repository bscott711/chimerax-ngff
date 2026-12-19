"""ChimeraX-NGFF: open OME-Zarr (OME-NGFF) images with ChimeraX's own numpy and imagecodecs."""

from chimerax.core.toolshed import BundleAPI


class _NGFFBundleAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def register_command(bi, ci, logger):
        # `ngff status`, `ngff trace start`, `ngff trace stop`: one pyproject table each
        from . import command

        command.register(ci.name, logger)

    @staticmethod
    def run_provider(session, name, mgr, **kw):
        if name == "s3":  # the fetch provider: the lower-cased database name of s3://...
            from chimerax.open_command import FetcherInfo

            class NGFFS3FetcherInfo(FetcherInfo):
                def fetch(self, session, ident, format_name, ignore_cache, **kw):
                    # ident is "//bucket/key" for s3://bucket/key (ChimeraX splits at the first
                    # colon); errors stay UserError, as ChimeraX rewraps IOError as "Cannot open".
                    from .open import open_ngff
                    return open_ngff(session, "s3:" + ident, None, **kw)

                @property
                def fetch_args(self):
                    return {}  # the format's open_args (series, bits, ...) are merged in

            return NGFFS3FetcherInfo()

        from chimerax.open_command import OpenerInfo

        class NGFFOpenerInfo(OpenerInfo):
            def open(self, session, data, file_name, **kw):
                from .open import open_ngff
                # ChimeraX does not convert the classifier's "batch:false" to a bool, so
                # pyproject-built openers run in batch mode: data is then a list of paths
                # and file_name is the open command's name option (or None).
                paths = data if isinstance(data, (list, tuple)) else [data]
                models, messages = [], []
                for path in paths:
                    name = file_name if len(paths) == 1 else None
                    m, msg = open_ngff(session, path, name, **kw)
                    models.extend(m)
                    messages.append(msg)
                return models, "\n".join(messages)

            @property
            def open_args(self):
                from chimerax.core.commands import BoolArg, IntArg, StringArg
                return {"series": StringArg, "bits": IntArg, "homeview": BoolArg, "align": BoolArg}

        return NGFFOpenerInfo()


bundle_api = _NGFFBundleAPI()
