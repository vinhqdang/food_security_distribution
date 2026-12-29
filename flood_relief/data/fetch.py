"""Downloads the public data used by estimate.py into a folder: python fetch.py FOLDER. The raw files are not kept in the
repository; sources and terms are in README.md."""
import json
import os
import sys
import urllib.parse
import urllib.request

AG = "https://services2.arcgis.com/"
LAYERS = {"charleston.json": AG + "tQaXW7Zb1Vphzvgd/arcgis/rest/services/History_Flood_Closures_with_Conditions/FeatureServer/0",
          "wa.json": AG + "cHGEnmsJ165IBJRM/arcgis/rest/services/Incidents_Historical_2016_2017/FeatureServer/0"}
HDX = "https://data.humdata.org/api/3/action/package_show?id=mozambique-displacement-data-daily-sites-tracking-iom-dtm"


def get(u):
    return urllib.request.urlopen(u, timeout=60).read()


def main(out):
    os.makedirs(os.path.join(out, "moz"), exist_ok=True)
    for name, url in LAYERS.items():
        rows = []
        while True:
            q = urllib.parse.urlencode(dict(where="1=1", outFields="*", returnGeometry="false", f="json",
                                            resultOffset=len(rows), resultRecordCount=1000, orderByFields="OBJECTID"))
            r = json.loads(get(url + "/query?" + q))
            rows += [f["attributes"] for f in r["features"]]
            if not r["features"] or not r.get("exceededTransferLimit"):
                break
        json.dump(rows, open(os.path.join(out, name), "w"))
        print(name, len(rows))
    for r in json.loads(get(HDX))["result"]["resources"]:
        open(os.path.join(out, "moz", r["name"].strip().replace("/", "_") + ".xlsx"), "wb").write(get(r["url"]))


if __name__ == "__main__":
    main(sys.argv[1])
