"""
This file contains an euler forward/explicit euler (EE) and Runge Kutta 4 (RK4) kernel that calculates the zonal (u) and meridional (v) tidal transport using the tidal constituents provided in the FES2014 dataset (https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes/description-fes2014.html)
by the FES2014 dateset (https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes/description-fes2014.html)
In addition is contains the a function to initialize the fields of the tidal constituents. At the moment 11 tidal constitutents 
(M2, S2, N2, K1, O1, Q1, M4, K2, P1, Mf, Mm) are loaded (same as the ones used in CMEMS NORTHWESTSHELF_ANALYSIS_FORECAST_PHY_004_013 dataset
The tidal currents are calculated using (here given for the zonal velocity only) (source: Godin 1972):
         __ 
U_tide = >  f_i(t)*A^u_i(x)*cos[omega_i*(t-t0)+u_i(t)+V_i(t0)-phi^u_i(x)] 
         ‾‾i in constituents 

with ^u indicates u (zonal) component. The FES2014 dataset contains the amplitude A^u_i(x) and phase phi^u_i(x) for 34 tidal constiduents at an 1/16 deg grid. 
omega_i is the frequency of the constituent (given in table 2 in Schureman (1958)). V_i(t0) repsresents phase shift with respect 
to absolute time and depends on solar and lunar elements at absolute time (formulas given in table 2 in Schureman (1958))
The nodal phase correction (depending ons moons node) is given by u_i(t). The formulas are again given in table 2 in Schureman (1958))
 
The code provided here uses Parcels 3 and is an update of the code written by Mirial Sterl for parcels 2 (https://github.com/OceanParcels/Tides_GlobalOceanPlastic) 
that was used in Sterl et al. 2020 https://doi.org/10.1029/2019JC015583 

The code was benchmarked using the code of Miriam Sterl for parcels 2 (https://github.com/OceanParcels/Tides_GlobalOceanPlastic) 
and by comparing to the utides and vtides field of the CMEMS GLOBAL_ANALYSIS_FORECAST_PHY_001_024_SMOC dataset 
(no perfect agreement is expected for the second comparison as the tidal fields of CMEMCS GLOBAL are averaged per hour)

@author: MeikeBos
date: 2024-04-12

"""


import os 
import math
from datetime import datetime

import numpy as np 
import xarray as xr
from parcels import  Field



def getclosest_ij(lats, lons, latpt, lonpt):
    """
    Function to find the index of the closest point to a certain lon/lat value.
    """
    # find squared distance of every point on grid
    dist_sq = (lats - latpt)**2 + (lons - lonpt)**2  
    # 1D index of minimum dist_sq element
    minindex_flattened = np.nanargmin(dist_sq)  
    # return 2D index for latvals and lonvals arrays from 1D index
    return np.unravel_index(minindex_flattened,
                            lats.shape)  




def create_tidal_fieldset(fieldset,starttime):
    """
    function that creates fieldset from FES2014 data with 11 tidal constituents: M2, S2, N2, K1, O1, Q1, M4, K2, P1, Mf, Mm. 
    The tidal field is added to the fieldset of another velocity field (e.g. global currents) that starts at time starttime (datetime type). 
    """
    #path to FES2014 dataset:
    directory_FES2014 = '/storage/shared/oceanparcels/input_data/FES2014Data/'

    #rescale factors for degrees and hours
    deg2rad = math.pi/180.0
    hours2s = 1/3600.0

    #origin of time for tides calculation: 1 jan 1900, 00:00:00 UCT
    t0= datetime(1900,1,1,0,0,0)
    #print((starttime-t0).total_days())
    #datetime(2016,4,1,0,30,0,0)
    #time in seconds between origin of time for tides and starttime simulation
    fieldset.add_constant("t0rel",(starttime-t0).total_seconds())

    #  mean longitude (in degrees) of solar and lunar elements 1 jan 1900 00:00:00 UCT (source: Schureman (1958) Table 1 page 163 and FES2014 code: https://github.com/CNES/aviso-fes/blob/main/src/prediction.c )
    p0 = 334.3837214 #Lunar perigee
    T0 = 180.0 #solar angle relative to Greenwich
    h0 = 280.1895015# Sun
    s0 = 277.0248# Moon
    N0 =  259.1560563# Moons node

    #rate of change of moons note in degree per second  (source: Schureman (1958) Table 1 page 163)
    RN = -0.00220641341#rate of change of nodal mode in degrees per hour
    
    #convert to radians and add N0 and RN to field (used in velocity tides calculation for each timestep)
    p0 = math.fmod(p0, 360.0) * deg2rad
    T0 = math.fmod(T0, 360.0) * deg2rad
    h0 = math.fmod(h0, 360.0) * deg2rad
    s0 = math.fmod(s0, 360.0) * deg2rad
    fieldset.add_constant("N0",N0 * deg2rad)
    fieldset.add_constant("RN",RN * deg2rad)

    
    #Dictionary of tidal constitutens, names indicates name in FES2014 dataset, omega gives its frequency and 
    # V_t0 is V(t0) the phase shift with repsect to absolute time as given by table 2 in Schureman (1958))
    tides={"M2": {"name": "m2", "omega": 28.9841042*deg2rad*hours2s, "V_t0" : 2*T0 - 2*s0 + 2*h0 },
           "S2": {"name": "s2", "omega": 30.0000000*deg2rad*hours2s, "V_t0" : 2*T0  },
           "N2": {"name": "n2", "omega": 28.4397295*deg2rad*hours2s, "V_t0" : 2*T0 - 3*s0 + 2*h0 + p0 },
           "K1": {"name": "k1", "omega": 15.0410686*deg2rad*hours2s, "V_t0" : T0 + h0 - 90*deg2rad },
           "O1": {"name": "o1", "omega": 13.9430356*deg2rad*hours2s, "V_t0" : T0 - 2*s0 + h0 + 90*deg2rad },
           "Q1": {"name": "q1", "omega": 13.3986609*deg2rad*hours2s, "V_t0" : T0 - 3*s0 + h0 + p0 + 90*deg2rad },
           "M4": {"name": "m4", "omega": 57.9682084*deg2rad*hours2s, "V_t0" : 4 * T0 - 4*s0 + 4*h0 },
           "K2": {"name": "k2", "omega": 30.0821373*deg2rad*hours2s, "V_t0" : 2*T0 + 2*h0 },
           "P1": {"name": "p1", "omega": 14.9589314*deg2rad*hours2s, "V_t0" : T0 - h0 + 90*deg2rad },
           "Mf": {"name": "mf", "omega":  1.0980331*deg2rad*hours2s, "V_t0" : 2*s0 },
           "Mm": {"name": "mm", "omega":  0.5443747*deg2rad*hours2s, "V_t0" : s0 - p0 }
           }
    
    dimensions_Ua = {"data": "Ua", "lat": "lat", "lon": "lon"}
    dimensions_Ug = {"data": "Ug", "lat": "lat", "lon": "lon"}
    dimensions_Va = {"data": "Va", "lat": "lat", "lon": "lon"}
    dimensions_Vg = {"data": "Vg", "lat": "lat", "lon": "lon"} 


    #### select indices if you want to only load part of the dataset
    selection = True#True#True # set to true of you only want to look at local region, use False if you want to load in part of dataset
    if selection:
        lat_min = 50
        lat_max = 55
        lon_min = -30
        lon_max = -25
        #FES2014 tidal fields have longitudes defined from 0...360 degrees (so -180...0 --> 180...360)
        if lon_max < 0 :
            lon_max+=360
        if lon_min < 0 : 
            lon_min+=360
        
        #load one file to find indices corresponding to prediscribed min and max lat and lon values
        filenameU=os.path.join(directory_FES2014,"eastward_velocity",tides["M2"]["name"]+".nc")#
        test_data = xr.open_dataset(filenameU) 
        latvals = test_data["lat"].values
        lonvals = test_data["lon"].values
        #put lon and lat valus on grid       
        latvals_grid, lonvals_grid = np.meshgrid(latvals,lonvals) 
        
        #find indices closest to prediscribed lat and longitudes
        iy_min, ix_min = getclosest_ij(latvals_grid, lonvals_grid, lat_min,lon_min)
        iy_max, ix_max = getclosest_ij(latvals_grid, lonvals_grid, lat_max, lon_max)
        ix_min -= 1
        ix_max += 1
        iy_min -= 1
        iy_max += 1
        if(lon_min<lon_max):  #selection of longitudes does not cross end of FES2014 grid
            indices = {"lat": range(ix_min, ix_max), "lon": range(iy_min, iy_max)}
        else: #selection of longitudes does cross end of FES2014 grid
            iy_end = lonvals.size
            indices = {"lat": range(ix_min, ix_max),"lon": list(range(0, iy_max)) + list(range(iy_min,iy_end))}
    else:
        indices = {}
    # add tidal field of each constituent in tides dictionary to fieldset
    for tide in tides:
        filenameU=os.path.join(directory_FES2014,"eastward_velocity/",tides[tide]["name"]+".nc")
        filenameV=os.path.join(directory_FES2014,"northward_velocity/",tides[tide]["name"]+".nc")
        #read in zonal amplitude- and phase-field
        Ua=Field.from_netcdf(filenameU, {"Ua"+tides[tide]["name"]:"Ua"}, dimensions_Ua, fieldtype="U",indices=indices, allow_time_extrapolation=True) #no time dimensions, so allow_time_extrapolation is automatically set to true
        Ua.set_scaling_factor(1e-2) #rescale from cm to m
        
        Ug=Field.from_netcdf(filenameU, {"Ug"+tides[tide]["name"]:"Ug"}, dimensions_Ug, indices=indices, allow_time_extrapolation=True)
        Ug.set_scaling_factor(deg2rad) #rescale from degrees to radians

        #read in meridional amplitude- and phase-field
        Va=Field.from_netcdf(filenameV, {"Va"+tides[tide]["name"]:"Va"}, dimensions_Va, fieldtype="V",indices=indices, allow_time_extrapolation=True)
        Va.set_scaling_factor(1e-2) #rescale from cm to m
 
        Vg=Field.from_netcdf(filenameV, {"Vg"+tides[tide]["name"]:"Vg"}, dimensions_Vg, indices=indices, allow_time_extrapolation=True)
        Vg.set_scaling_factor(deg2rad) #rescale from degrees to radians

        #add to fields and constants V(t0) and omega to fieldset
        fieldset.add_field(Ua)
        fieldset.add_field(Ug)
        fieldset.add_field(Va)
        fieldset.add_field(Vg)
        fieldset.add_constant("omega"+tides[tide]["name"],tides[tide]["omega"])
        fieldset.add_constant("V_"+tides[tide]["name"],tides[tide]["V_t0"])

        #print list of added tidal constituents
        print("added tide "+tides[tide]["name"]+" to field")

    #add periodic in zonal direction if needed:
    if(selection == False):
        fieldset.add_periodic_halo(zonal=True, meridional = False, halosize =5)
    elif(lon_min>lon_max):
        fieldset.add_periodic_halo(zonal=True, meridional = False, halosize =5)
    



def Tides_Kernel_EE(particle,fieldset,time):
    """
    Kernel that calculates the tidal currents at the location of the particle and advects the particle based on the tidal velocity using an Euler forward (EE) scheme
    """

    #Moons node at time of particle 
    N=math.fmod(fieldset.N0 + fieldset.RN*(time+fieldset.t0rel)/3600, 2*math.pi) # in radians

    #values used in nodal modulation amplitude and nodal phase correction calculation depending on moons node N
    I = math.acos(0.91370 - 0.03569*math.cos(N)) #obliquity of moons orbit
    tanN = math.tan(0.5*N) 
    at1 = math.atan(1.01883*tanN)
    at2 = math.atan(0.64412*tanN)
    nu = at1 - at2
    xi = -at1 - at2 + N
    nup = math.atan(math.sin(2*I) * math.sin(nu)/(math.sin(2*I) * math.cos(nu) + 0.3347))
    nupp = math.atan(math.sin(I)**2*math.sin(2*nu)/(math.sin(I)**2*math.cos(2*nu)+ 0.0727))
    

    
    ##nodal modulation amplitude f_i for all tidal consituents (source Schureman (1958) Table 2)
    f_m2= math.cos(0.5*I)**4/0.9154
    f_s2 = 1
    f_n2 = f_m2
    f_k1 = math.sqrt(0.8965*math.sin(2*I)**2 + 0.6001*math.sin(2*I)*math.cos(nu) + 0.1006)
    f_o1 = math.sin(I)*math.cos(0.5*I)**2/0.38
    f_q1 = f_o1
    f_m4 = f_m2**2
    f_k2 = math.sqrt(19.0444*math.sin(I)**4 + 2.7702*math.sin(I)**2*math.cos(2*nu) +0.0981)
    f_p1 = 1
    f_mf = math.sin(I)**2 / 0.1578
    f_mm =(2/3 - math.sin(I)**2)/0.5021

    # nodal phase corection u_i for all tidal constituents (source Schureman (1958) Table 2)
    u_m2 = 2*xi - 2*nu
    u_s2 = 0
    u_n2 = u_m2
    u_k1 = -nup
    u_o1 = 2*xi - nu
    u_q1 = u_o1
    u_m4 = 2*u_m2
    u_k2 = -2*nupp
    u_p1 = 0
    u_mf = -2*xi
    u_mm = 0

    #FES2014 tidal fields have longitudes defined from 0...360 degrees (so -180...0 --> 180...360)
    lon = particle.lon
    if (lon < 0):
        lon += 360

    #amplitude zonal
    A_Um2 = f_m2*fieldset.Uam2[time, particle.depth, particle.lat, lon]
    A_Us2 = f_s2*fieldset.Uas2[time, particle.depth, particle.lat, lon]
    A_Un2 = f_n2*fieldset.Uan2[time, particle.depth, particle.lat, lon]
    A_Uk1 = f_k1*fieldset.Uak1[time, particle.depth, particle.lat, lon]
    A_Uo1 = f_o1*fieldset.Uao1[time, particle.depth, particle.lat, lon]
    A_Uq1 = f_q1*fieldset.Uaq1[time, particle.depth, particle.lat, lon]
    A_Um4 = f_m4*fieldset.Uam4[time, particle.depth, particle.lat, lon]
    A_Uk2 = f_k2*fieldset.Uak2[time, particle.depth, particle.lat, lon]
    A_Up1 = f_p1*fieldset.Uap1[time, particle.depth, particle.lat, lon]
    A_Umf = f_mf*fieldset.Uamf[time, particle.depth, particle.lat, lon]
    A_Umm = f_mm*fieldset.Uamm[time, particle.depth, particle.lat, lon]

    #phase zonal
    ph_Um2 = fieldset.omegam2*(time + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Ugm2[time, particle.depth, particle.lat, lon]
    ph_Us2 = fieldset.omegas2*(time + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Ugs2[time, particle.depth, particle.lat, lon]
    ph_Un2 = fieldset.omegan2*(time + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Ugn2[time, particle.depth, particle.lat, lon]
    ph_Uk1 = fieldset.omegak1*(time + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Ugk1[time, particle.depth, particle.lat, lon]
    ph_Uo1 = fieldset.omegao1*(time + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Ugo1[time, particle.depth, particle.lat, lon]
    ph_Uq1 = fieldset.omegaq1*(time + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Ugq1[time, particle.depth, particle.lat, lon]
    ph_Um4 = fieldset.omegam4*(time + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Ugm4[time, particle.depth, particle.lat, lon]
    ph_Uk2 = fieldset.omegak2*(time + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Ugk2[time, particle.depth, particle.lat, lon]
    ph_Up1 = fieldset.omegap1*(time + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Ugp1[time, particle.depth, particle.lat, lon]
    ph_Umf = fieldset.omegamf*(time + fieldset.t0rel)+fieldset.V_mf + u_mf - fieldset.Ugmf[time, particle.depth, particle.lat, lon]
    ph_Umm = fieldset.omegamm*(time + fieldset.t0rel)+fieldset.V_mm + u_mm - fieldset.Ugmm[time, particle.depth, particle.lat, lon]

    #amplitude meridional
    A_Vm2 = f_m2*fieldset.Vam2[time, particle.depth, particle.lat, lon]
    A_Vs2 = f_s2*fieldset.Vas2[time, particle.depth, particle.lat, lon]
    A_Vn2 = f_n2*fieldset.Van2[time, particle.depth, particle.lat, lon]
    A_Vk1 = f_k1*fieldset.Vak1[time, particle.depth, particle.lat, lon]
    A_Vo1 = f_o1*fieldset.Vao1[time, particle.depth, particle.lat, lon]
    A_Vq1 = f_q1*fieldset.Vaq1[time, particle.depth, particle.lat, lon]
    A_Vm4 = f_m4*fieldset.Vam4[time, particle.depth, particle.lat, lon]
    A_Vk2 = f_k2*fieldset.Vak2[time, particle.depth, particle.lat, lon]
    A_Vp1 = f_p1*fieldset.Vap1[time, particle.depth, particle.lat, lon]
    A_Vmf = f_mf*fieldset.Vamf[time, particle.depth, particle.lat, lon]
    A_Vmm = f_mm*fieldset.Vamm[time, particle.depth, particle.lat, lon]

    #phase meridional 
    ph_Vm2 = fieldset.omegam2*(time + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Vgm2[time, particle.depth, particle.lat, lon]
    ph_Vs2 = fieldset.omegas2*(time + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Vgs2[time, particle.depth, particle.lat, lon]
    ph_Vn2 = fieldset.omegan2*(time + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Vgn2[time, particle.depth, particle.lat, lon]
    ph_Vk1 = fieldset.omegak1*(time + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Vgk1[time, particle.depth, particle.lat, lon]
    ph_Vo1 = fieldset.omegao1*(time + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Vgo1[time, particle.depth, particle.lat, lon]
    ph_Vq1 = fieldset.omegaq1*(time + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Vgq1[time, particle.depth, particle.lat, lon]
    ph_Vm4 = fieldset.omegam4*(time + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Vgm4[time, particle.depth, particle.lat, lon]
    ph_Vk2 = fieldset.omegak2*(time + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Vgk2[time, particle.depth, particle.lat, lon]
    ph_Vp1 = fieldset.omegap1*(time + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Vgp1[time, particle.depth, particle.lat, lon]
    ph_Vmf = fieldset.omegamf*(time + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Vgmf[time, particle.depth, particle.lat, lon]
    ph_Vmm = fieldset.omegamm*(time + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Vgmm[time, particle.depth, particle.lat, lon]

    #calculate velocity due to all tidal constituents
    Utide = (
        + A_Um2*math.cos(ph_Um2) 
        + A_Us2*math.cos(ph_Us2) 
        + A_Un2*math.cos(ph_Un2) 
        + A_Uk1*math.cos(ph_Uk1) 
        + A_Uo1*math.cos(ph_Uo1) 
        + A_Uq1*math.cos(ph_Uq1) 
        + A_Um4*math.cos(ph_Um4) 
        + A_Uk2*math.cos(ph_Uk2)
        + A_Up1*math.cos(ph_Up1)
        + A_Umf*math.cos(ph_Umf)
        + A_Umm*math.cos(ph_Umm) 
    )

    Vtide = (
        + A_Vm2*math.cos(ph_Vm2)
        + A_Vs2*math.cos(ph_Vs2)
        + A_Vn2*math.cos(ph_Vn2)
        + A_Vk1*math.cos(ph_Vk1)
        + A_Vo1*math.cos(ph_Vo1)
        + A_Vq1*math.cos(ph_Vq1)
        + A_Vm4*math.cos(ph_Vm4)
        + A_Vk2*math.cos(ph_Vk2)
        + A_Vp1*math.cos(ph_Vp1)
        + A_Vmf*math.cos(ph_Vmf)
        + A_Vmm*math.cos(ph_Vmm)
      )
    
    ##Euler forward integration scheme
    particle_dlon += Utide*particle.dt
    particle_dlat += Vtide*particle.dt



def Tides_Kernel_RK4(particle,fieldset,time):
    """
    Kernel that calculates the tidal currents at the location of the particle and advects the particle based on the tidal velocity using an Runge-Kutta 4 (RK4) scheme
    """
    #FES2014 tidal fields have longitudes defined from 0...360 degrees (so -180...0 --> 180...360)


    #Moons node at time of particle, since N only varies very slowly over time, we take them constant over time step dt
    N=math.fmod(fieldset.N0 + fieldset.RN*(time+fieldset.t0rel)/3600, 2*math.pi) # in radians

    #values used in nodal modulation amplitude and nodal phase correction calculation depending on moons node N
    I = math.acos(0.91370 - 0.03569*math.cos(N)) #obliquity of moons orbit
    tanN = math.tan(0.5*N) 
    at1 = math.atan(1.01883*tanN)
    at2 = math.atan(0.64412*tanN)
    nu = at1 - at2
    xi = -at1 - at2 + N
    nup = math.atan(math.sin(2*I) * math.sin(nu)/(math.sin(2*I) * math.cos(nu) + 0.3347))
    nupp = math.atan(math.sin(I)**2*math.sin(2*nu)/(math.sin(I)**2*math.cos(2*nu)+ 0.0727))

    ##nodal modulation amplitude f_i for all tidal consituents (source Schureman (1958) Table 2)
    f_m2= math.cos(0.5 * I)**4/0.9154
    f_s2 = 1
    f_n2 = f_m2
    f_k1 = math.sqrt(0.8965*math.sin(2*I)**2 + 0.6001*math.sin(2*I)*math.cos(nu) + 0.1006)
    f_o1 = math.sin(I)*math.cos(0.5*I)**2/0.38
    f_q1 = f_o1
    f_m4 = f_m2**2
    f_k2 = math.sqrt(19.0444*math.sin(I)**4 + 2.7702*math.sin(I)**2*math.cos(2*nu) +0.0981)
    f_p1 = 1
    f_mf = math.sin(I)**2 / 0.1578
    f_mm =( 2/3 - math.sin( I )**2 ) / 0.5021

    # nodal phase corection u_i for all tidal constituents (source Schureman (1958) Table 2)
    u_m2 = 2*xi - 2*nu
    u_s2 = 0
    u_n2 = u_m2
    u_k1 = -nup
    u_o1 = 2*xi - nu
    u_q1 = u_o1
    u_m4 = 2 * u_m2
    u_k2 = - 2*nupp
    u_p1 = 0
    u_mf = - 2 * xi
    u_mm = 0

    # Fourth-order Runge-Kutta method to advect particle
    lon = particle.lon
    if (lon < 0):
        lon += 360
    # ------------- STEP 1 ---------------
    t = time
    #amplitude zonal
    A_Um2 = f_m2*fieldset.Uam2[t, particle.depth, particle.lat, lon]
    A_Us2 = f_s2*fieldset.Uas2[t, particle.depth, particle.lat, lon]
    A_Un2 = f_n2*fieldset.Uan2[t, particle.depth, particle.lat, lon]
    A_Uk1 = f_k1*fieldset.Uak1[t, particle.depth, particle.lat, lon]
    A_Uo1 = f_o1*fieldset.Uao1[t, particle.depth, particle.lat, lon]
    A_Uq1 = f_q1*fieldset.Uaq1[t, particle.depth, particle.lat, lon]
    A_Um4 = f_m4*fieldset.Uam4[t, particle.depth, particle.lat, lon]
    A_Uk2 = f_k2*fieldset.Uak2[t, particle.depth, particle.lat, lon]
    A_Up1 = f_p1*fieldset.Uap1[t, particle.depth, particle.lat, lon]
    A_Umf = f_mf*fieldset.Uamf[t, particle.depth, particle.lat, lon]
    A_Umm = f_mm*fieldset.Uamm[t, particle.depth, particle.lat, lon]

    #phase zonal
    ph_Um2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Ugm2[t, particle.depth, particle.lat, lon]
    ph_Us2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Ugs2[t, particle.depth, particle.lat, lon]
    ph_Un2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Ugn2[t, particle.depth, particle.lat, lon]
    ph_Uk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Ugk1[t, particle.depth, particle.lat, lon]
    ph_Uo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Ugo1[t, particle.depth, particle.lat, lon]
    ph_Uq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Ugq1[t, particle.depth, particle.lat, lon]
    ph_Um4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Ugm4[t, particle.depth, particle.lat, lon]
    ph_Uk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Ugk2[t, particle.depth, particle.lat, lon]
    ph_Up1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Ugp1[t, particle.depth, particle.lat, lon]
    ph_Umf = fieldset.omegamf*(t + fieldset.t0rel)+fieldset.V_mf + u_mf - fieldset.Ugmf[t, particle.depth, particle.lat, lon]
    ph_Umm = fieldset.omegamm*(t + fieldset.t0rel)+fieldset.V_mm + u_mm - fieldset.Ugmm[t, particle.depth, particle.lat, lon]

    #amplitude meridional
    A_Vm2 = f_m2*fieldset.Vam2[t, particle.depth, particle.lat, lon]
    A_Vs2 = f_s2*fieldset.Vas2[t, particle.depth, particle.lat, lon]
    A_Vn2 = f_n2*fieldset.Van2[t, particle.depth, particle.lat, lon]
    A_Vk1 = f_k1*fieldset.Vak1[t, particle.depth, particle.lat, lon]
    A_Vo1 = f_o1*fieldset.Vao1[t, particle.depth, particle.lat, lon]
    A_Vq1 = f_q1*fieldset.Vaq1[t, particle.depth, particle.lat, lon]
    A_Vm4 = f_m4*fieldset.Vam4[t, particle.depth, particle.lat, lon]
    A_Vk2 = f_k2*fieldset.Vak2[t, particle.depth, particle.lat, lon]
    A_Vp1 = f_p1*fieldset.Vap1[t, particle.depth, particle.lat, lon]
    A_Vmf = f_mf*fieldset.Vamf[t, particle.depth, particle.lat, lon]
    A_Vmm = f_mm*fieldset.Vamm[t, particle.depth, particle.lat, lon]

    #phase meridional 
    ph_Vm2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Vgm2[t, particle.depth, particle.lat, lon]
    ph_Vs2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Vgs2[t, particle.depth, particle.lat, lon]
    ph_Vn2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Vgn2[t, particle.depth, particle.lat, lon]
    ph_Vk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Vgk1[t, particle.depth, particle.lat, lon]
    ph_Vo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Vgo1[t, particle.depth, particle.lat, lon]
    ph_Vq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Vgq1[t, particle.depth, particle.lat, lon]
    ph_Vm4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Vgm4[t, particle.depth, particle.lat, lon]
    ph_Vk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Vgk2[t, particle.depth, particle.lat, lon]
    ph_Vp1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Vgp1[t, particle.depth, particle.lat, lon]
    ph_Vmf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Vgmf[t, particle.depth, particle.lat, lon]
    ph_Vmm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Vgmm[t, particle.depth, particle.lat, lon]

    #calculate velocity due to all tidal constituents
    U1tide = (
        + A_Um2*math.cos(ph_Um2) 
        + A_Us2*math.cos(ph_Us2) 
        + A_Un2*math.cos(ph_Un2) 
        + A_Uk1*math.cos(ph_Uk1) 
        + A_Uo1*math.cos(ph_Uo1) 
        + A_Uq1*math.cos(ph_Uq1) 
        + A_Um4*math.cos(ph_Um4) 
        + A_Uk2*math.cos(ph_Uk2)
        + A_Up1*math.cos(ph_Up1)
        + A_Umf*math.cos(ph_Umf)
        + A_Umm*math.cos(ph_Umm) 
    )

    V1tide = (
        + A_Vm2*math.cos(ph_Vm2)
         + A_Vs2*math.cos(ph_Vs2)
        + A_Vn2*math.cos(ph_Vn2)
        + A_Vk1*math.cos(ph_Vk1)
        + A_Vo1*math.cos(ph_Vo1)
        + A_Vq1*math.cos(ph_Vq1)
        + A_Vm4*math.cos(ph_Vm4)
        + A_Vk2*math.cos(ph_Vk2)
        + A_Vp1*math.cos(ph_Vp1)
        + A_Vmf*math.cos(ph_Vmf)
        + A_Vmm*math.cos(ph_Vmm)
      )
    
    lon1,lat1 = (particle.lon + U1tide*0.5*particle.dt, particle.lat + V1tide*0.5*particle.dt)

    # ------------- STEP 2 ---------------
    #periodic bc
    if(lon1 < 0):
        lon1+=360
    t = time + 0.5*particle.dt
    #amplitude zonal
    A_Um2 = f_m2*fieldset.Uam2[t, particle.depth, lat1, lon1]
    A_Us2 = f_s2*fieldset.Uas2[t, particle.depth, lat1, lon1]
    A_Un2 = f_n2*fieldset.Uan2[t, particle.depth, lat1, lon1]
    A_Uk1 = f_k1*fieldset.Uak1[t, particle.depth, lat1, lon1]
    A_Uo1 = f_o1*fieldset.Uao1[t, particle.depth, lat1, lon1]
    A_Uq1 = f_q1*fieldset.Uaq1[t, particle.depth, lat1, lon1]
    A_Um4 = f_m4*fieldset.Uam4[t, particle.depth, lat1, lon1]
    A_Uk2 = f_k2*fieldset.Uak2[t, particle.depth, lat1, lon1]
    A_Up1 = f_p1*fieldset.Uap1[t, particle.depth, lat1, lon1]
    A_Umf = f_mf*fieldset.Uamf[t, particle.depth, lat1, lon1]
    A_Umm = f_mm*fieldset.Uamm[t, particle.depth, lat1, lon1]

    #phase zonal
    ph_Um2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Ugm2[t, particle.depth, lat1, lon1]
    ph_Us2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Ugs2[t, particle.depth, lat1, lon1]
    ph_Un2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Ugn2[t, particle.depth, lat1, lon1]
    ph_Uk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Ugk1[t, particle.depth, lat1, lon1]
    ph_Uo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Ugo1[t, particle.depth, lat1, lon1]
    ph_Uq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Ugq1[t, particle.depth, lat1, lon1]
    ph_Um4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Ugm4[t, particle.depth, lat1, lon1]
    ph_Uk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Ugk2[t, particle.depth, lat1, lon1]
    ph_Up1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Ugp1[t, particle.depth, lat1, lon1]
    ph_Umf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Ugmf[t, particle.depth, lat1, lon1]
    ph_Umm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Ugmm[t, particle.depth, lat1, lon1]

    #amplitude meridional
    A_Vm2 = f_m2*fieldset.Vam2[t, particle.depth, lat1, lon1]
    A_Vs2 = f_s2*fieldset.Vas2[t, particle.depth, lat1, lon1]
    A_Vn2 = f_n2*fieldset.Van2[t, particle.depth, lat1, lon1]
    A_Vk1 = f_k1*fieldset.Vak1[t, particle.depth, lat1, lon1]
    A_Vo1 = f_o1*fieldset.Vao1[t, particle.depth, lat1, lon1]
    A_Vq1 = f_q1*fieldset.Vaq1[t, particle.depth, lat1, lon1]
    A_Vm4 = f_m4*fieldset.Vam4[t, particle.depth, lat1, lon1]
    A_Vk2 = f_k2*fieldset.Vak2[t, particle.depth, lat1, lon1]
    A_Vp1 = f_p1*fieldset.Vap1[t, particle.depth, lat1, lon1]
    A_Vmf = f_mf*fieldset.Vamf[t, particle.depth, lat1, lon1]
    A_Vmm = f_mm*fieldset.Vamm[t, particle.depth, lat1, lon1]

    #phase meridional 
    ph_Vm2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Vgm2[t, particle.depth, lat1, lon1]
    ph_Vs2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Vgs2[t, particle.depth, lat1, lon1]
    ph_Vn2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Vgn2[t, particle.depth, lat1, lon1]
    ph_Vk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Vgk1[t, particle.depth, lat1, lon1]
    ph_Vo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Vgo1[t, particle.depth, lat1, lon1]
    ph_Vq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Vgq1[t, particle.depth, lat1, lon1]
    ph_Vm4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Vgm4[t, particle.depth, lat1, lon1]
    ph_Vk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Vgk2[t, particle.depth, lat1, lon1]
    ph_Vp1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Vgp1[t, particle.depth, lat1, lon1]
    ph_Vmf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Vgmf[t, particle.depth, lat1, lon1]
    ph_Vmm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Vgmm[t, particle.depth, lat1, lon1]

    #calculate velocity due to all tidal constituents
    U2tide = (
        + A_Um2*math.cos(ph_Um2) 
         + A_Us2*math.cos(ph_Us2) 
        + A_Un2*math.cos(ph_Un2) 
         + A_Uk1*math.cos(ph_Uk1) 
         + A_Uo1*math.cos(ph_Uo1) 
        + A_Uq1*math.cos(ph_Uq1) 
        + A_Um4*math.cos(ph_Um4) 
        + A_Uk2*math.cos(ph_Uk2)
        + A_Up1*math.cos(ph_Up1)
        + A_Umf*math.cos(ph_Umf)
        + A_Umm*math.cos(ph_Umm) 
    )

    V2tide = (
        + A_Vm2*math.cos(ph_Vm2)
         + A_Vs2*math.cos(ph_Vs2)
        + A_Vn2*math.cos(ph_Vn2)
         + A_Vk1*math.cos(ph_Vk1)
        + A_Vo1*math.cos(ph_Vo1)
        + A_Vq1*math.cos(ph_Vq1)
        + A_Vm4*math.cos(ph_Vm4)
        + A_Vk2*math.cos(ph_Vk2)
        + A_Vp1*math.cos(ph_Vp1)
        + A_Vmf*math.cos(ph_Vmf)
        + A_Vmm*math.cos(ph_Vmm)
      )
    
    lon2, lat2 = (particle.lon + U2tide*0.5*particle.dt, particle.lat + V2tide*0.5*particle.dt)  
    

    # ------------- STEP 3 ---------------
    #periodic bc
    if (lon2 < 0):
        lon2 += 360
    t = time + 0.5*particle.dt
    #amplitude zonal
    A_Um2 = f_m2*fieldset.Uam2[t, particle.depth, lat2, lon2]
    A_Us2 = f_s2*fieldset.Uas2[t, particle.depth, lat2, lon2]
    A_Un2 = f_n2*fieldset.Uan2[t, particle.depth, lat2, lon2]
    A_Uk1 = f_k1*fieldset.Uak1[t, particle.depth, lat2, lon2]
    A_Uo1 = f_o1*fieldset.Uao1[t, particle.depth, lat2, lon2]
    A_Uq1 = f_q1*fieldset.Uaq1[t, particle.depth, lat2, lon2]
    A_Um4 = f_m4*fieldset.Uam4[t, particle.depth, lat2, lon2]
    A_Uk2 = f_k2*fieldset.Uak2[t, particle.depth, lat2, lon2]
    A_Up1 = f_p1*fieldset.Uap1[t, particle.depth, lat2, lon2]
    A_Umf = f_mf*fieldset.Uamf[t, particle.depth, lat2, lon2]
    A_Umm = f_mm*fieldset.Uamm[t, particle.depth, lat2, lon2]

    #phase zonal
    ph_Um2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Ugm2[t, particle.depth, lat2, lon2]
    ph_Us2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Ugs2[t, particle.depth, lat2, lon2]
    ph_Un2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Ugn2[t, particle.depth, lat2, lon2]
    ph_Uk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Ugk1[t, particle.depth, lat2, lon2]
    ph_Uo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Ugo1[t, particle.depth, lat2, lon2]
    ph_Uq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Ugq1[t, particle.depth, lat2, lon2]
    ph_Um4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Ugm4[t, particle.depth, lat2, lon2]
    ph_Uk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Ugk2[t, particle.depth, lat2, lon2]
    ph_Up1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Ugp1[t, particle.depth, lat2, lon2]
    ph_Umf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Ugmf[t, particle.depth, lat2, lon2]
    ph_Umm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Ugmm[t, particle.depth, lat2, lon2]

    #amplitude meridional
    A_Vm2 = f_m2*fieldset.Vam2[t, particle.depth, lat2, lon2]
    A_Vs2 = f_s2*fieldset.Vas2[t, particle.depth, lat2, lon2]
    A_Vn2 = f_n2*fieldset.Van2[t, particle.depth, lat2, lon2]
    A_Vk1 = f_k1*fieldset.Vak1[t, particle.depth, lat2, lon2]
    A_Vo1 = f_o1*fieldset.Vao1[t, particle.depth, lat2, lon2]
    A_Vq1 = f_q1*fieldset.Vaq1[t, particle.depth, lat2, lon2]
    A_Vm4 = f_m4*fieldset.Vam4[t, particle.depth, lat2, lon2]
    A_Vk2 = f_k2*fieldset.Vak2[t, particle.depth, lat2, lon2]
    A_Vp1 = f_p1*fieldset.Vap1[t, particle.depth, lat2, lon2]
    A_Vmf = f_mf*fieldset.Vamf[t, particle.depth, lat2, lon2]
    A_Vmm = f_mm*fieldset.Vamm[t, particle.depth, lat2, lon2]

    #phase meridional 
    ph_Vm2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Vgm2[t, particle.depth, lat2, lon2]
    ph_Vs2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Vgs2[t, particle.depth, lat2, lon2]
    ph_Vn2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Vgn2[t, particle.depth, lat2, lon2]
    ph_Vk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Vgk1[t, particle.depth, lat2, lon2]
    ph_Vo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Vgo1[t, particle.depth, lat2, lon2]
    ph_Vq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Vgq1[t, particle.depth, lat2, lon2]
    ph_Vm4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Vgm4[t, particle.depth, lat2, lon2]
    ph_Vk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Vgk2[t, particle.depth, lat2, lon2]
    ph_Vp1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Vgp1[t, particle.depth, lat2, lon2]
    ph_Vmf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Vgmf[t, particle.depth, lat2, lon2]
    ph_Vmm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Vgmm[t, particle.depth, lat2, lon2]

    #calculate velocity due to all tidal constituents
    U3tide = (
        + A_Um2*math.cos(ph_Um2) 
        + A_Us2*math.cos(ph_Us2) 
        + A_Un2*math.cos(ph_Un2) 
        + A_Uk1*math.cos(ph_Uk1) 
        + A_Uo1*math.cos(ph_Uo1) 
        + A_Uq1*math.cos(ph_Uq1) 
        + A_Um4*math.cos(ph_Um4) 
        + A_Uk2*math.cos(ph_Uk2)
        + A_Up1*math.cos(ph_Up1)
        + A_Umf*math.cos(ph_Umf)
        + A_Umm*math.cos(ph_Umm) 
    )

    V3tide = (
        + A_Vm2*math.cos(ph_Vm2)
        + A_Vs2*math.cos(ph_Vs2)
        + A_Vn2*math.cos(ph_Vn2)
        + A_Vk1*math.cos(ph_Vk1)
        + A_Vo1*math.cos(ph_Vo1)
        + A_Vq1*math.cos(ph_Vq1)
        + A_Vm4*math.cos(ph_Vm4)
        + A_Vk2*math.cos(ph_Vk2)
        + A_Vp1*math.cos(ph_Vp1)
        + A_Vmf*math.cos(ph_Vmf)
        + A_Vmm*math.cos(ph_Vmm)
      )
    lon3, lat3 = (particle.lon + U3tide*particle.dt, particle.lat + V3tide*particle.dt)

    # ------------- STEP 4 ---------------
    if (lon3 < 0):
        lon3 += 360
    #amplitude zonal
    t=time+ particle.dt
    A_Um2 = f_m2*fieldset.Uam2[t, particle.depth, lat3, lon3]
    A_Us2 = f_s2*fieldset.Uas2[t, particle.depth, lat3, lon3]
    A_Un2 = f_n2*fieldset.Uan2[t, particle.depth, lat3, lon3]
    A_Uk1 = f_k1*fieldset.Uak1[t, particle.depth, lat3, lon3]
    A_Uo1 = f_o1*fieldset.Uao1[t, particle.depth, lat3, lon3]
    A_Uq1 = f_q1*fieldset.Uaq1[t, particle.depth, lat3, lon3]
    A_Um4 = f_m4*fieldset.Uam4[t, particle.depth, lat3, lon3]
    A_Uk2 = f_k2*fieldset.Uak2[t, particle.depth, lat3, lon3]
    A_Up1 = f_p1*fieldset.Uap1[t, particle.depth, lat3, lon3]
    A_Umf = f_mf*fieldset.Uamf[t, particle.depth, lat3, lon3]
    A_Umm = f_mm*fieldset.Uamm[t, particle.depth, lat3, lon3]

    #phase zonal
    ph_Um2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Ugm2[t, particle.depth, lat3, lon3]
    ph_Us2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Ugs2[t, particle.depth, lat3, lon3]
    ph_Un2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Ugn2[t, particle.depth, lat3, lon3]
    ph_Uk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Ugk1[t, particle.depth, lat3, lon3]
    ph_Uo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Ugo1[t, particle.depth, lat3, lon3]
    ph_Uq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Ugq1[t, particle.depth, lat3, lon3]
    ph_Um4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Ugm4[t, particle.depth, lat3, lon3]
    ph_Uk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Ugk2[t, particle.depth, lat3, lon3]
    ph_Up1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Ugp1[t, particle.depth, lat3, lon3]
    ph_Umf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Ugmf[t, particle.depth, lat3, lon3]
    ph_Umm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Ugmm[t, particle.depth, lat3, lon3]

    #amplitude meridional
    A_Vm2 = f_m2*fieldset.Vam2[t, particle.depth, lat3, lon3]
    A_Vs2 = f_s2*fieldset.Vas2[t, particle.depth, lat3, lon3]
    A_Vn2 = f_n2*fieldset.Van2[t, particle.depth, lat3, lon3]
    A_Vk1 = f_k1*fieldset.Vak1[t, particle.depth, lat3, lon3]
    A_Vo1 = f_o1*fieldset.Vao1[t, particle.depth, lat3, lon3]
    A_Vq1 = f_q1*fieldset.Vaq1[t, particle.depth, lat3, lon3]
    A_Vm4 = f_m4*fieldset.Vam4[t, particle.depth, lat3, lon3]
    A_Vk2 = f_k2*fieldset.Vak2[t, particle.depth, lat3, lon3]
    A_Vp1 = f_p1*fieldset.Vap1[t, particle.depth, lat3, lon3]
    A_Vmf = f_mf*fieldset.Vamf[t, particle.depth, lat3, lon3]
    A_Vmm = f_mm*fieldset.Vamm[t, particle.depth, lat3, lon3]

    #phase meridional 
    ph_Vm2 = fieldset.omegam2*(t + fieldset.t0rel) + fieldset.V_m2 + u_m2 - fieldset.Vgm2[t, particle.depth, lat3, lon3]
    ph_Vs2 = fieldset.omegas2*(t + fieldset.t0rel) + fieldset.V_s2 + u_s2 - fieldset.Vgs2[t, particle.depth, lat3, lon3]
    ph_Vn2 = fieldset.omegan2*(t + fieldset.t0rel) + fieldset.V_n2 + u_n2 - fieldset.Vgn2[t, particle.depth, lat3, lon3]
    ph_Vk1 = fieldset.omegak1*(t + fieldset.t0rel) + fieldset.V_k1 + u_k1 - fieldset.Vgk1[t, particle.depth, lat3, lon3]
    ph_Vo1 = fieldset.omegao1*(t + fieldset.t0rel) + fieldset.V_o1 + u_o1 - fieldset.Vgo1[t, particle.depth, lat3, lon3]
    ph_Vq1 = fieldset.omegaq1*(t + fieldset.t0rel) + fieldset.V_q1 + u_q1 - fieldset.Vgq1[t, particle.depth, lat3, lon3]
    ph_Vm4 = fieldset.omegam4*(t + fieldset.t0rel) + fieldset.V_m4 + u_m4 - fieldset.Vgm4[t, particle.depth, lat3, lon3]
    ph_Vk2 = fieldset.omegak2*(t + fieldset.t0rel) + fieldset.V_k2 + u_k2 - fieldset.Vgk2[t, particle.depth, lat3, lon3]
    ph_Vp1 = fieldset.omegap1*(t + fieldset.t0rel) + fieldset.V_p1 + u_p1 - fieldset.Vgp1[t, particle.depth, lat3, lon3]
    ph_Vmf = fieldset.omegamf*(t + fieldset.t0rel) + fieldset.V_mf + u_mf - fieldset.Vgmf[t, particle.depth, lat3, lon3]
    ph_Vmm = fieldset.omegamm*(t + fieldset.t0rel) + fieldset.V_mm + u_mm - fieldset.Vgmm[t, particle.depth, lat3, lon3]

    #calculate velocity due to all tidal constituents
    U4tide = (
        + A_Um2*math.cos(ph_Um2) 
        + A_Us2*math.cos(ph_Us2) 
        + A_Un2*math.cos(ph_Un2) 
        + A_Uk1*math.cos(ph_Uk1) 
        + A_Uo1*math.cos(ph_Uo1) 
        + A_Uq1*math.cos(ph_Uq1) 
        + A_Um4*math.cos(ph_Um4) 
        + A_Uk2*math.cos(ph_Uk2)
        + A_Up1*math.cos(ph_Up1)
        + A_Umf*math.cos(ph_Umf)
        + A_Umm*math.cos(ph_Umm) 
    )

    V4tide = (
        + A_Vm2*math.cos(ph_Vm2)
        + A_Vs2*math.cos(ph_Vs2)
        + A_Vn2*math.cos(ph_Vn2)
        + A_Vk1*math.cos(ph_Vk1)
        + A_Vo1*math.cos(ph_Vo1)
        + A_Vq1*math.cos(ph_Vq1)
        + A_Vm4*math.cos(ph_Vm4)
        + A_Vk2*math.cos(ph_Vk2)
        + A_Vp1*math.cos(ph_Vp1)
        + A_Vmf*math.cos(ph_Vmf)
        + A_Vmm*math.cos(ph_Vmm)
      )
    
    particle_dlon += (U1tide + 2*U2tide + 2*U3tide + U4tide)/6. * particle.dt
    particle_dlat += (V1tide + 2*V2tide + 2*V3tide + V4tide)/6. * particle.dt