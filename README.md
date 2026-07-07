# pipeline-cristalina-querencia-randomforest-cerrado



Complex Cerrado land use challenges automated mapping. Domain shift drops machine learning performance across regions due to phenological and soil variations. This report details a Python pipeline testing Random Forest transferability between Cristalina, Goiás and Querência, Mato Grosso (Brazil) using 50km buffers.



CerradoMind: Spatial Transferability \& LULC Mapping Benchmark



An advanced Geospatial Data Science and Machine Learning pipeline designed to evaluate the spatial transferability of land cover classification models across distinct agricultural frontiers in the Brazilian Cerrado biome.  This project benchmarks how a Random Forest classifier, optimized with feature-engineered remote sensing indices (NDVI), scales when trained in one geographic region (Cristalina, GO) and deployed blindly in another (Querência, MT).



🎯 Project Overview \& Objective



In remote sensing and GeoAI, models often suffer from a performance drop when applied outside their training bounds due to regional shifts in crop phenology, soil reflectance, and seasonal dynamics.  



CerradoMind addresses this challenge by:



Dynamic Geographic Processing: Generating precise 50km metric buffers (UTM projection tracking) around regional coordinates to benchmark agricultural hubs.  Spectral Resource Engineering: Simulating physics-based target interactions for Sentinel-2 MSI spectral bands (Green, Red, NIR, SWIR) and computing embedded features like NDVI.  Transferability Benchmarking: Quantifying the generalization gap between Intra-region classification vs. Inter-region domain generalization.



🛠️ Tech Stack \& Key Architectures



Core Geospatial Data Stack: geopandas, shapely (high-fidelity geometric operations \& CRS management).  Machine Learning Framework: scikit-learn (Random Forest architecture \& advanced classification metrics).  Cloud \& Big Earth Data Integration: Ready for google-earth-engine (ee) API handling.  Data Visualization: matplotlib, seaborn (for confusion matrices, variable split impact, and false-color synthesis).



📈 Pipeline Highlights \& Methodology\[Coordinate Anchor] ➔ \[UTM Reprojection] ➔ \[50km Buffer Generation] ➔ \[WGS84 Conversion]

&#x20;                                                                             │

\[Feature Importance] 🗠 \[Random Forest Engine] ◀ \[NDVI Computation] ◀ \[Spectral Signatures]



Geographic Standardization: Converts point coordinates into localized metric UTM grids (Zone 23S for Cristalina and Zone 22S for Querência) to calculate distortion-free 50km physical impact buffers.  Feature Engineering: Beyond raw Sentinel-2 reflectance inputs ($B3, B4, B8, B11$), the pipeline injects the Normalized Difference Vegetation Index (NDVI) directly into the array structure to capture chlorophyll activity:

&#x20;

&#x20;$$\\text{NDVI} = \\frac{\\text{B8 (NIR)} - \\text{B4 (Red)}}{\\text{B8 (NIR)} + \\text{B4 (Red)}}$$



The Data Shift Simulation: Introduces physical sensor variations (e.g., harvesting crop cycles) to accurately model how real-world spatial generalization failures happen.  



📊 Evaluation Outputs (Examples)



The model evaluates performance across three distinct target land profiles: Native Vegetation, Pasture, and Intensive Center-Pivot Agriculture.  Intra-Region Accuracy Grid: Demonstrates local optimization limits.  



Spatial Transferability Matrix: Visualizes exactly where the model struggles (e.g., misclassifying pastures as agricultural fields) due to geographic domain drift.  



False-Color Composite Simulation (NIR-Red-Green): Mimics real-world sensor arrays to highlight vegetative vigor and center-pivot geometries.





🚀 Getting Started



Prerequisites



Make sure you have Python 3.8+ installed.  Installation



Clone this repository:



Bashgit clone https://github.com/ddosoares/pipeline-cristalina-querencia-randomforest-cerrado.git



cd pipeline-cristalina-querencia-randomforest-cerrado



Install the necessary packages:



Bashpip install numpy geopandas matplotlib seaborn shapely scikit-learn



(Optional) Install and authenticate Google Earth Engine for advanced cloud-native workflows:  



Bashpip install earthengine-api



Run the pipeline script:Bashpython main.py



🤝 Contributing: How to Help



Contributions are highly encouraged! This repository serves as a framework to scale up GeoAI benchmarks for South American biomes.



Here is how you can add value:



Add Vision-Language Models (VLM) / Deep Learning: Integrate CNN or Transformer baselines (e.g., U-Net or Segment Anything for Geospatial) alongside the Random Forest algorithm.



Real Satellite Data Ingestion: Transition the simulation layer into live asset streaming from Sentinel-2 or CBERS-4A via STAC APIs or Google Earth Engine.



Hyperparameter Tuning: Introduce cross-validation frameworks or active learning loops.  



Step-by-Step for Contributors:



Fork the Project.



Create your Feature Branch (git checkout -b feature/AmazingGeoAI).



Commit your Changes (git commit -m 'Add Deep Learning Baseline').



Push to the Branch (git push origin feature/AmazingGeoAI).



Open a Pull Request.



📄 License



Distributed under the MIT License. See LICENSE for more details.



👨‍💻 Author \& Contact



Daniel Soares



PhD candidate Researcher in Applied Geosciences | Geospatial Data Scientist | Geoscience Institute | University of Brasília



Email: ddosoares@gmail.com



LinkedIn: daniel-dosoares



Portfolio: github.com/ddosoares



\*\*(Something I find quite relevant)\*\*



\## 📊 Evaluation Outputs \& Deep-Dive Analysis



The model evaluates performance across three distinct target land profiles: \*\*Native Vegetation, Pasture, and Intensive Center-Pivot Agriculture\*\*.



\### The Transferability Paradox: Perfect Stability ($1.00$ Accuracy)



During our spatial transferability tests (training on \*\*Cristalina\*\* and testing on \*\*Querência\*\*), an interesting phenomenon occurs in the Confusion Matrix: certain classes maintain a perfect accuracy of \*\*$1.00$\*\*, matching the local performance exactly. 



While a $1.00$ score initially looks like an ideal generalization, in real-world remote sensing it opens critical technical discussions:



\* \*\*Spectral Invariance\*\*: Targets such as dense native vegetation (Cerradão) or intensive agricultural pivots at peak vigor have very distinct spectral signatures (very high NIR and low red). The model is able to perfectly isolate these extremes in both regions.



\* \*\*The "Data Cleansing" Artifact\*\*: Since the current data uses simulated normal distributions based on the physics of the target, the model found perfectly linear decision boundaries that eliminate the common noise of real satellite images (such as cloud shadows, terrain, or atmospheric variations).



\---



\## 💡 Future Research \& Discussion Points (Brainstorming for Contributors)



If you are looking to contribute or evaluate this portfolio, here are the key architectural gaps we need to untangle regarding this perfect transferability:



1\. \*\*Live STAC/GEE Data Ingestion (Breaking the Simulation)\*\*



&#x20;  \* \*The Goal\*: Replace the statistical simulation with real Sentinel-2 and CBERS-4A imagery via Google Earth Engine. 



&#x20;  \* \*The Hypothesis\*: Real-world atmospheric attenuation, soil moisture differences, and look-angle distortions between Goiás (Cristalina) and Mato Grosso (Querência) will naturally degrade that $1.00$ accuracy, exposing the true domain shift.



2\. \*\*Cross-Domain Feature Drift Analysis\*\*



&#x20;  \* \*The Goal\*: Implement a script to plot the Statistical Distance (like Wasserstein Distance or Jensen-Shannon Divergence) between the features ($X$) of Cristalina and Querência.



&#x20;  \* \*The Hypothesis\*: If the distance between the two regions' greenness profiles is close to zero, it proves the feature space is identical. If it's high and the accuracy is still $1.00$, it indicates the Random Forest's `max\_depth=12` might be overfitting to a synthetic boundary.



3\. \*\*Advanced Robustness Benchmarks\*\*



&#x20;  \* \*The Goal\*: Introduce Adversarial Perturbations or artificial Gaussian Noise to the test set ($X\_{que}$) to see at what threshold of "image noise" the perfect $1.00$ score begins to collapse.



&#x20;  \* \*The Hypothesis\*: This will help us map the exact resilience curve of the Random Forest ensemble before needing a Deep Learning architecture (like a U-Net or MLP).



Thank you! 

