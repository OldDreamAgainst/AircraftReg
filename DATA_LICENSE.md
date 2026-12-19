# AircraftReg Data Release and Copyright Compliance Policy

1. **No Raw Third-Party Image Hosting:**
   Original aviation photographs referenced by the AircraftReg benchmark originate from public portals (PlanePictures, Wikimedia Commons, FlightAware, and AirPics) and remain the intellectual property of their respective photographers and copyright holders. This repository **does not host, mirror, or redistribute raw third-party image files**.

2. **Manifest-Only Academic Release:**
   Upon paper acceptance, the AircraftReg benchmark release will consist strictly of:
   - Image-level metadata and public source URL manifests;
   - Human-verified three-state labels (`readable`, `unreadable`, `none`), normalized bounding-box annotations, and alphanumeric registration transcriptions;
   - Strict metadata-isolated split definitions (`Train-Strict`, `Distill-Pool`, `Val-Strict`, `Val-Recog`, `Benchmark`) and checksum / perceptual-hash audit manifests.

3. **Permitted Use & Attribution:**
   The AircraftReg annotations and metadata are provided strictly for **non-commercial academic research and reproducible benchmarking** under CC BY-NC 4.0. Researchers retrieving images via source URLs must respect each source portal's Terms of Service, rate limits, and photographer attribution licenses.

4. **Takedown / Removal Requests:**
   If any copyright holder wishes to remove a source URL reference from the manifest, please open a GitHub issue specifying the record ID and it will be promptly removed.
