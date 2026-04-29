# AI_captioning_system

# Project Objective 
The primary objective of this project is to design, implement, and validate a complete end-to
end Machine Learning pipeline that empowers visually impaired individuals with a fast, 
reliable, and privacy-first tool for understanding the content of digital images. The system 
automatically processes an input image, generates a highly descriptive and spatially detailed 
natural language caption, and delivers that caption as synthesized speech—all without any 
external network communication or data transmission. 
A secondary objective is to demonstrate the practical viability of combining state-of-the-art 
Transformer-based computer vision models with offline speech synthesis on commodity 
consumer hardware, targeting a total end-to-end latency of under three seconds on a standard 
CPU. The system is further designed with extensibility in mind, providing a modular 
foundation for future enhancements in detection accuracy, multi-language support, and edge 
deployment. 

# Motivation 
Globally, an estimated 2.2 billion people live with a form of visual impairment, a significant 
proportion of whom navigate digital environments that are structurally designed for sighted 
users. The proliferation of image-centric content across the modern internet—social media 
feeds, news articles, educational platforms, and e-commerce interfaces—creates a profound 
and persistent accessibility gap. While the Web Content Accessibility Guidelines (WCAG) 
mandate the provision of alternative text for images, the vast majority of images online remain 
without meaningful descriptions. 
Existing screen reader tools are largely limited to reading user-provided or developer-defined 
alt-text, which is frequently absent, superficial, or technically encoded. Cloud-based captioning 
services, while increasingly capable, introduce unacceptable latency for real-time interaction 
and raise legitimate privacy concerns regarding the transmission of personal and sensitive 
imagery to remote servers. 
This project was conceived to directly address these limitations: to build an intelligent 
captioning assistant that is fast enough to use in real-time, powerful enough to describe 
complex visual scenes with spatial accuracy, and private by architectural design—running 
entirely on the user's local device with zero external data dependencies.
